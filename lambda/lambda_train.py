#!/usr/bin/env python3
"""
Lambda Cloud Training CLI for CellSAM3.

Usage:
    python lambda/lambda_train.py list-instances
    python lambda/lambda_train.py status
    python lambda/lambda_train.py launch --instance-type gpu_2x_a100 --config configs/cellsam3.yaml
    python lambda/lambda_train.py ssh <instance-name>
    python lambda/lambda_train.py terminate <instance-name>
    python lambda/lambda_train.py download-checkpoints <instance-name> ./checkpoints/
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))
from lambda_api import LambdaCloudAPI, LambdaCloudAPIError


def load_env():
    """Load environment variables from .lambda.env file."""
    env_file = Path(__file__).parent.parent / ".lambda.env"
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())


def preflight_checks(config_path: str = None, require_wandb: bool = False) -> bool:
    """Validate environment before expensive API calls."""
    checks = [
        ("Lambda API key", lambda: os.getenv("LAMBDA_API_KEY")),
        ("SSH key name", lambda: os.getenv("LAMBDA_SSH_KEY_NAME")),
    ]

    if config_path:
        checks.append(("Config file exists", lambda: Path(config_path).exists()))

    if require_wandb:
        checks.append(("Wandb API key", lambda: os.getenv("WANDB_API_KEY")))
        checks.append(("HuggingFace token", lambda: os.getenv("HF_TOKEN")))

    all_passed = True
    for name, check in checks:
        try:
            if check():
                print(f"  [OK] {name}")
            else:
                print(f"  [MISSING] {name}")
                all_passed = False
        except Exception as e:
            print(f"  [ERROR] {name}: {e}")
            all_passed = False

    return all_passed


def get_instance_by_name(api: LambdaCloudAPI, name: str) -> dict:
    """Find instance by name or ID."""
    result = api.list_instances()
    instances = result.get("data", [])

    for instance in instances:
        if instance.get("name") == name or instance.get("id") == name:
            return instance

    return None


def cmd_list_instances(args):
    """List available instance types and their availability."""
    api = LambdaCloudAPI()
    result = api.list_instance_types()
    instance_types = result.get("data", {})

    print("\nAvailable Instance Types:")
    print("-" * 80)
    print(f"{'Instance Type':<25} {'Available Regions':<55}")
    print("-" * 80)

    for name, info in sorted(instance_types.items()):
        regions = info.get("regions_with_capacity_available", [])
        if regions:
            region_names = [r.get("name", "?") for r in regions]
            regions_str = ", ".join(region_names)
        else:
            regions_str = "(no capacity)"

        print(f"{name:<25} {regions_str:<55}")

    print("-" * 80)


def cmd_status(args):
    """Show status of running instances."""
    api = LambdaCloudAPI()
    result = api.list_instances()
    instances = result.get("data", [])

    if not instances:
        print("\nNo running instances.")
        return

    print("\nRunning Instances:")
    print("-" * 100)
    print(f"{'Name':<30} {'Type':<20} {'IP':<16} {'Region':<15} {'Status':<10}")
    print("-" * 100)

    for inst in instances:
        name = inst.get("name", inst.get("id", "?")[:8])
        inst_type = inst.get("instance_type", {}).get("name", "?")
        ip = inst.get("ip", "pending")
        region = inst.get("region", {}).get("name", "?")
        status = inst.get("status", "?")

        print(f"{name:<30} {inst_type:<20} {ip:<16} {region:<15} {status:<10}")

    print("-" * 100)
    print(f"\nTotal: {len(instances)} instance(s)")


def cmd_ssh_keys(args):
    """List registered SSH keys."""
    api = LambdaCloudAPI()
    result = api.list_ssh_keys()
    keys = result.get("data", [])

    if not keys:
        print("\nNo SSH keys registered.")
        print("Add one at: https://cloud.lambdalabs.com/ssh-keys")
        return

    print("\nRegistered SSH Keys:")
    print("-" * 60)
    print(f"{'Name':<30} {'ID':<30}")
    print("-" * 60)

    for key in keys:
        print(f"{key.get('name', '?'):<30} {key.get('id', '?'):<30}")

    print("-" * 60)


def cmd_filesystems(args):
    """List persistent filesystems."""
    api = LambdaCloudAPI()
    result = api.list_filesystems()
    filesystems = result.get("data", [])

    if not filesystems:
        print("\nNo persistent filesystems.")
        print("Create one at: https://cloud.lambdalabs.com/file-systems")
        return

    print("\nPersistent Filesystems:")
    print("-" * 80)
    print(f"{'Name':<25} {'Region':<15} {'ID':<40}")
    print("-" * 80)

    for fs in filesystems:
        name = fs.get("name", "?")
        region = fs.get("region", {}).get("name", "?")
        fs_id = fs.get("id", "?")
        print(f"{name:<25} {region:<15} {fs_id:<40}")

    print("-" * 80)


def cmd_launch(args):
    """Launch a training instance."""
    print("\nPreflight checks:")
    if not preflight_checks(args.config, require_wandb=True):
        print("\nPreflight checks failed. Fix the issues above and try again.")
        return 1

    api = LambdaCloudAPI()

    # Get SSH key name
    ssh_key_name = os.getenv("LAMBDA_SSH_KEY_NAME")

    # Validate filesystem exists if specified
    filesystem_names = None
    if args.filesystem:
        result = api.list_filesystems()
        filesystems = result.get("data", [])
        fs_names = [fs.get("name") for fs in filesystems]
        if args.filesystem not in fs_names:
            print(f"\nError: Filesystem '{args.filesystem}' not found.")
            print(f"Available filesystems: {', '.join(fs_names) or 'none'}")
            return 1
        filesystem_names = [args.filesystem]

    # Validate instance type availability
    result = api.list_instance_types()
    instance_types = result.get("data", {})

    if args.instance_type not in instance_types:
        print(f"\nError: Instance type '{args.instance_type}' not found.")
        print(f"Available types: {', '.join(sorted(instance_types.keys()))}")
        return 1

    # Check region availability
    type_info = instance_types[args.instance_type]
    available_regions = type_info.get("regions_with_capacity_available", [])

    if not available_regions:
        print(f"\nError: No capacity available for {args.instance_type}")
        return 1

    # Auto-select region if not specified
    region = args.region
    if not region:
        region = available_regions[0].get("name")
        print(f"\nAuto-selected region: {region}")
    else:
        region_names = [r.get("name") for r in available_regions]
        if region not in region_names:
            print(f"\nError: Region '{region}' not available for {args.instance_type}")
            print(f"Available regions: {', '.join(region_names)}")
            return 1

    # Generate instance name
    name = args.name or f"cellsam3-{int(time.time())}"

    print(f"\nLaunching instance:")
    print(f"  Type: {args.instance_type}")
    print(f"  Region: {region}")
    print(f"  Name: {name}")
    print(f"  SSH Key: {ssh_key_name}")
    print(f"  Filesystem: {args.filesystem or 'none'}")
    print(f"  Config: {args.config}")

    if not args.yes:
        response = input("\nProceed? [y/N] ")
        if response.lower() != "y":
            print("Aborted.")
            return 0

    # Launch instance
    print("\nLaunching instance...")
    result = api.launch_instance(
        instance_type=args.instance_type,
        region=region,
        ssh_key_names=[ssh_key_name],
        filesystem_names=filesystem_names,
        name=name,
    )

    instance_ids = result.get("data", {}).get("instance_ids", [])
    if not instance_ids:
        print("Error: No instance ID returned")
        return 1

    instance_id = instance_ids[0]
    print(f"Instance launched: {instance_id}")

    # Wait for instance to be ready
    print("\nWaiting for instance to be ready (this may take 5-15 minutes)...")
    max_wait = 900  # 15 minutes
    start_time = time.time()

    while time.time() - start_time < max_wait:
        result = api.get_instance(instance_id)
        instance = result.get("data", {})
        status = instance.get("status", "unknown")
        ip = instance.get("ip")

        elapsed = int(time.time() - start_time)
        print(f"  [{elapsed}s] Status: {status}, IP: {ip or 'pending'}", end="\r")

        if status == "active" and ip:
            print(f"\n\nInstance ready!")
            print(f"  IP: {ip}")
            print(f"  SSH: ssh ubuntu@{ip}")
            break

        if status in ("terminated", "terminating", "failed"):
            print(f"\n\nError: Instance {status}")
            return 1

        time.sleep(10)
    else:
        print(f"\n\nTimeout waiting for instance. Check status with: python lambda/lambda_train.py status")
        return 1

    # If --setup flag, run setup script
    if args.setup:
        print("\nRunning setup script...")
        setup_result = run_setup(ip, args.config)
        if setup_result != 0:
            print("Setup failed. SSH into instance to debug.")
            return 1

    print(f"\nInstance {name} is ready!")
    print(f"\nNext steps:")
    print(f"  SSH: ssh ubuntu@{ip}")
    print(f"  Terminate: python lambda/lambda_train.py terminate {name}")
    return 0


def run_setup(ip: str, config_path: str) -> int:
    """Run setup script on remote instance."""
    lambda_dir = Path(__file__).parent

    # Upload setup scripts
    scripts = ["setup_instance.sh", "launch_training.sh"]
    for script in scripts:
        script_path = lambda_dir / script
        if script_path.exists():
            print(f"  Uploading {script}...")
            subprocess.run(
                ["scp", "-o", "StrictHostKeyChecking=no", str(script_path), f"ubuntu@{ip}:/tmp/"],
                check=True,
            )

    # Upload config
    print(f"  Uploading config {config_path}...")
    subprocess.run(
        ["scp", "-o", "StrictHostKeyChecking=no", config_path, f"ubuntu@{ip}:/tmp/config.yaml"],
        check=True,
    )

    # Run setup script
    print("  Running setup_instance.sh...")
    result = subprocess.run(
        ["ssh", "-o", "StrictHostKeyChecking=no", f"ubuntu@{ip}", "bash /tmp/setup_instance.sh"],
    )

    return result.returncode


def cmd_ssh(args):
    """SSH into an instance."""
    api = LambdaCloudAPI()
    instance = get_instance_by_name(api, args.instance_name)

    if not instance:
        print(f"Error: Instance '{args.instance_name}' not found")
        return 1

    ip = instance.get("ip")
    if not ip:
        print(f"Error: Instance '{args.instance_name}' has no IP (status: {instance.get('status')})")
        return 1

    print(f"Connecting to {args.instance_name} ({ip})...")
    os.execvp("ssh", ["ssh", "-o", "StrictHostKeyChecking=no", f"ubuntu@{ip}"])


def cmd_terminate(args):
    """Terminate an instance."""
    api = LambdaCloudAPI()
    instance = get_instance_by_name(api, args.instance_name)

    if not instance:
        print(f"Error: Instance '{args.instance_name}' not found")
        return 1

    instance_id = instance.get("id")
    name = instance.get("name", instance_id[:8])
    ip = instance.get("ip", "?")

    print(f"\nTerminating instance:")
    print(f"  Name: {name}")
    print(f"  ID: {instance_id}")
    print(f"  IP: {ip}")

    if not args.yes:
        response = input("\nAre you sure? [y/N] ")
        if response.lower() != "y":
            print("Aborted.")
            return 0

    api.terminate_instances([instance_id])
    print(f"\nInstance {name} terminated.")
    return 0


def cmd_download_checkpoints(args):
    """Download checkpoints from an instance."""
    api = LambdaCloudAPI()
    instance = get_instance_by_name(api, args.instance_name)

    if not instance:
        print(f"Error: Instance '{args.instance_name}' not found")
        return 1

    ip = instance.get("ip")
    if not ip:
        print(f"Error: Instance '{args.instance_name}' has no IP")
        return 1

    # Create local directory
    local_path = Path(args.local_path)
    local_path.mkdir(parents=True, exist_ok=True)

    # Download checkpoints
    remote_path = args.remote_path or "/home/ubuntu/experiments/"
    print(f"Downloading checkpoints from {ip}:{remote_path} to {local_path}...")

    result = subprocess.run([
        "rsync", "-avz", "--progress",
        "-e", "ssh -o StrictHostKeyChecking=no",
        f"ubuntu@{ip}:{remote_path}",
        str(local_path),
    ])

    if result.returncode == 0:
        print(f"\nCheckpoints downloaded to {local_path}")
    else:
        print(f"\nDownload failed with code {result.returncode}")

    return result.returncode


def cmd_upload_data(args):
    """Upload data to a running instance or new temporary instance."""
    print("\nData upload is handled by upload_data.sh script.")
    print("See: lambda/upload_data.sh")
    print("\nFor manual upload to a running instance:")
    print(f"  rsync -avz --progress /data1/cellsam/compiled_v3/ ubuntu@<IP>:/data/")
    return 0


def main():
    load_env()

    parser = argparse.ArgumentParser(
        description="Lambda Cloud Training CLI for CellSAM3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # list-instances
    p = subparsers.add_parser("list-instances", help="List available instance types")
    p.set_defaults(func=cmd_list_instances)

    # status
    p = subparsers.add_parser("status", help="Show running instances")
    p.set_defaults(func=cmd_status)

    # ssh-keys
    p = subparsers.add_parser("ssh-keys", help="List registered SSH keys")
    p.set_defaults(func=cmd_ssh_keys)

    # filesystems
    p = subparsers.add_parser("filesystems", help="List persistent filesystems")
    p.set_defaults(func=cmd_filesystems)

    # launch
    p = subparsers.add_parser("launch", help="Launch a training instance")
    p.add_argument("--instance-type", "-t", required=True, help="Instance type (e.g., gpu_2x_a100)")
    p.add_argument("--region", "-r", help="Region (auto-selected if not specified)")
    p.add_argument("--config", "-c", required=True, help="Training config file")
    p.add_argument("--filesystem", "-f", help="Persistent filesystem to attach")
    p.add_argument("--name", "-n", help="Instance name")
    p.add_argument("--setup", "-s", action="store_true", help="Run setup script after launch")
    p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation")
    p.set_defaults(func=cmd_launch)

    # ssh
    p = subparsers.add_parser("ssh", help="SSH into an instance")
    p.add_argument("instance_name", help="Instance name or ID")
    p.set_defaults(func=cmd_ssh)

    # terminate
    p = subparsers.add_parser("terminate", help="Terminate an instance")
    p.add_argument("instance_name", help="Instance name or ID")
    p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation")
    p.set_defaults(func=cmd_terminate)

    # download-checkpoints
    p = subparsers.add_parser("download-checkpoints", help="Download checkpoints from instance")
    p.add_argument("instance_name", help="Instance name or ID")
    p.add_argument("local_path", help="Local directory to save checkpoints")
    p.add_argument("--remote-path", help="Remote path (default: /home/ubuntu/experiments/)")
    p.set_defaults(func=cmd_download_checkpoints)

    # upload-data
    p = subparsers.add_parser("upload-data", help="Upload training data")
    p.add_argument("--filesystem", "-f", help="Target filesystem name")
    p.set_defaults(func=cmd_upload_data)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    try:
        return args.func(args) or 0
    except LambdaCloudAPIError as e:
        print(f"\nError: {e}")
        return 1
    except KeyboardInterrupt:
        print("\nAborted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
