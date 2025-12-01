"""
Minimal wrapper for Lambda Cloud API.

API Documentation: https://docs.lambda.ai/api/cloud
Base URL: https://cloud.lambdalabs.com/api/v1

Authentication: Bearer token via LAMBDA_API_KEY environment variable
"""

import os
import requests
from typing import Optional


class LambdaCloudAPIError(Exception):
    """Exception for Lambda Cloud API errors."""
    pass


class LambdaCloudAPI:
    """Minimal wrapper for Lambda Cloud API."""

    BASE_URL = "https://cloud.lambdalabs.com/api/v1"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("LAMBDA_API_KEY")
        if not self.api_key:
            raise LambdaCloudAPIError(
                "LAMBDA_API_KEY not set. "
                "Get your API key from https://cloud.lambdalabs.com/api-keys"
            )
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })

    def _request(self, method: str, endpoint: str, **kwargs) -> dict:
        """Make API request with error handling."""
        url = f"{self.BASE_URL}{endpoint}"
        try:
            response = self.session.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            error_msg = f"API error: {e}"
            try:
                error_data = response.json()
                if "error" in error_data:
                    error_msg = f"API error: {error_data['error'].get('message', str(error_data))}"
            except Exception:
                pass
            raise LambdaCloudAPIError(error_msg) from e
        except requests.exceptions.RequestException as e:
            raise LambdaCloudAPIError(f"Request failed: {e}") from e

    def list_instance_types(self) -> dict:
        """
        List available instance types and their availability.

        Returns:
            dict: Instance types with availability info

        Example response:
            {"data": {"gpu_1x_a10": {"regions_with_capacity_available": [...]}}}
        """
        return self._request("GET", "/instance-types")

    def list_instances(self) -> dict:
        """
        List all running instances.

        Returns:
            dict: List of running instances

        Example response:
            {"data": [{"id": "abc123", "name": "my-instance", "ip": "1.2.3.4", ...}]}
        """
        return self._request("GET", "/instances")

    def get_instance(self, instance_id: str) -> dict:
        """
        Get details for a specific instance.

        Args:
            instance_id: Instance ID

        Returns:
            dict: Instance details
        """
        return self._request("GET", f"/instances/{instance_id}")

    def launch_instance(
        self,
        instance_type: str,
        region: str,
        ssh_key_names: list[str],
        filesystem_names: Optional[list[str]] = None,
        name: Optional[str] = None,
        quantity: int = 1,
    ) -> dict:
        """
        Launch a new instance.

        Args:
            instance_type: Instance type (e.g., "gpu_2x_a100")
            region: Region name (e.g., "us-west-1")
            ssh_key_names: List of SSH key names to add
            filesystem_names: Optional list of filesystem names to attach
            name: Optional instance name
            quantity: Number of instances (default: 1)

        Returns:
            dict: Launched instance info with IDs and IPs

        Example response:
            {"data": {"instance_ids": ["abc123"]}}
        """
        payload = {
            "instance_type_name": instance_type,
            "region_name": region,
            "ssh_key_names": ssh_key_names,
            "quantity": quantity,
        }
        if filesystem_names:
            payload["file_system_names"] = filesystem_names
        if name:
            payload["name"] = name

        return self._request("POST", "/instance-operations/launch", json=payload)

    def terminate_instances(self, instance_ids: list[str]) -> dict:
        """
        Terminate instances.

        Args:
            instance_ids: List of instance IDs to terminate

        Returns:
            dict: Termination result
        """
        payload = {"instance_ids": instance_ids}
        return self._request("POST", "/instance-operations/terminate", json=payload)

    def restart_instances(self, instance_ids: list[str]) -> dict:
        """
        Restart instances.

        Args:
            instance_ids: List of instance IDs to restart

        Returns:
            dict: Restart result
        """
        payload = {"instance_ids": instance_ids}
        return self._request("POST", "/instance-operations/restart", json=payload)

    def list_ssh_keys(self) -> dict:
        """
        List registered SSH keys.

        Returns:
            dict: List of SSH keys

        Example response:
            {"data": [{"id": "abc123", "name": "my-key", "public_key": "ssh-rsa..."}]}
        """
        return self._request("GET", "/ssh-keys")

    def add_ssh_key(self, name: str, public_key: str) -> dict:
        """
        Add a new SSH key.

        Args:
            name: Key name
            public_key: Public key content

        Returns:
            dict: Created key info
        """
        payload = {"name": name, "public_key": public_key}
        return self._request("POST", "/ssh-keys", json=payload)

    def delete_ssh_key(self, key_id: str) -> dict:
        """
        Delete an SSH key.

        Args:
            key_id: Key ID to delete

        Returns:
            dict: Deletion result
        """
        return self._request("DELETE", f"/ssh-keys/{key_id}")

    def list_filesystems(self) -> dict:
        """
        List persistent filesystems.

        Returns:
            dict: List of filesystems

        Example response:
            {"data": [{"id": "abc123", "name": "my-fs", "region": "us-west-1"}]}
        """
        return self._request("GET", "/file-systems")


def test_api_connection():
    """Quick test of API connection."""
    try:
        api = LambdaCloudAPI()
        print("Testing Lambda Cloud API connection...")

        # Test listing instance types
        result = api.list_instance_types()
        instance_types = result.get("data", {})
        print(f"  Found {len(instance_types)} instance types")

        # Test listing SSH keys
        result = api.list_ssh_keys()
        keys = result.get("data", [])
        print(f"  Found {len(keys)} SSH keys")

        # Test listing filesystems
        result = api.list_filesystems()
        filesystems = result.get("data", [])
        print(f"  Found {len(filesystems)} filesystems")

        # Test listing instances
        result = api.list_instances()
        instances = result.get("data", [])
        print(f"  Found {len(instances)} running instances")

        print("API connection successful!")
        return True
    except LambdaCloudAPIError as e:
        print(f"API connection failed: {e}")
        return False


if __name__ == "__main__":
    test_api_connection()
