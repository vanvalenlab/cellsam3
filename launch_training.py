#!/usr/bin/env python
import os, sys
from hydra import initialize_config_dir, compose
from hydra.utils import instantiate

sys.path.insert(0, '/workspace/sam3')

def single_proc_run(local_rank, main_port, cfg, world_size):
    # Set environment variables for distributed training
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(main_port)
    os.environ['RANK'] = str(local_rank)
    os.environ['LOCAL_RANK'] = str(local_rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    
    # Register OmegaConf resolvers
    from sam3.train.utils.train_utils import register_omegaconf_resolvers
    try:
        register_omegaconf_resolvers()
    except Exception as e:
        print(f'Resolver registration: {e}')
    
    # Trainer handles distributed init internally
    print(f'[Rank {local_rank}] Instantiating trainer...')
    trainer = instantiate(cfg.trainer, _recursive_=False)
    
    print(f'[Rank {local_rank}] Starting training...')
    trainer.run()
    
    print(f'[Rank {local_rank}] Training complete!')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('--num-gpus', type=int, default=1)
    args = parser.parse_args()
    
    with initialize_config_dir(config_dir='/workspace/sam3/sam3/train/conf', version_base='1.2'):
        cfg = compose(config_name=args.config)
    
    print(f'Max epochs: {cfg.trainer.max_epochs}')
    print(f'Wandb: {cfg.trainer.logging.wandb_writer is not None}')
    print(f'Semantic losses: {cfg.cellsam_config.loss.loss_fn_semantic_seg}')
    
    single_proc_run(local_rank=0, main_port=12355, cfg=cfg, world_size=1)
