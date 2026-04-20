import datetime, os, logging
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import H2GB  # noqa, register custom modules
from H2GB.agg_runs import agg_runs
from H2GB.optimizer.extra_optimizers import ExtendedSchedulerConfig

from H2GB.graphgym.cmd_args import parse_args
from H2GB.graphgym.config import (cfg, dump_cfg,
                                             set_cfg, load_cfg,
                                             makedirs_rm_exist)
from H2GB.graphgym.loader import create_loader
from H2GB.graphgym.logger import setup_printing
from H2GB.graphgym.optimizer import create_optimizer, \
    create_scheduler, OptimizerConfig
from H2GB.graphgym.model_builder import create_model
from H2GB.graphgym.train import train
from H2GB.graphgym.utils.comp_budget import params_count
from H2GB.graphgym.utils.device import auto_select_device
from H2GB.graphgym.register import train_dict
from torch_geometric import seed_everything

from H2GB.finetuning import load_pretrained_model_cfg, \
    init_model_from_pretrained
from H2GB.logger import create_logger
from H2GB.utils import (new_optimizer_config, new_scheduler_config, \
                             custom_set_out_dir, custom_set_run_dir)


torch.backends.cuda.matmul.allow_tf32 = True  # Default False in PyTorch 1.12+
torch.backends.cudnn.allow_tf32 = True  # Default True


def run():
    global cfg
    def distributed_settings(args):
        world_size = int(os.environ.get('WORLD_SIZE', '1'))
        local_rank = int(os.environ.get('LOCAL_RANK', str(args.local_rank)))
        if world_size <= 1:
            return False, 0, local_rank

        if not torch.cuda.is_available():
            raise RuntimeError('Distributed training requires CUDA devices.')
        if local_rank < 0:
            raise RuntimeError('LOCAL_RANK is required for distributed launch.')

        if not dist.is_initialized():
            dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(local_rank)
        return True, dist.get_rank(), local_rank

    def run_loop_settings():
        """Create main loop execution settings based on the current cfg.

        Configures the main execution loop to run in one of two modes:
        1. 'multi-seed' - Reproduces default behaviour of GraphGym when
            args.repeats controls how many times the experiment run is repeated.
            Each iteration is executed with a random seed set to an increment from
            the previous one, starting at initial cfg.seed.
        2. 'multi-split' - Executes the experiment run over multiple dataset splits,
            these can be multiple CV splits or multiple standard splits. The random
            seed is reset to the initial cfg.seed value for each run iteration.

        Returns:
            List of run IDs for each loop iteration
            List of rng seeds to loop over
            List of dataset split indices to loop over
        """
        if len(cfg.run_multiple_splits) == 0:
            # 'multi-seed' run mode
            num_iterations = args.repeat
            seeds = [cfg.seed + x for x in range(num_iterations)]
            split_indices = [cfg.dataset.split_index] * num_iterations
            run_ids = seeds
        else:
            # 'multi-split' run mode
            if args.repeat != 1:
                raise NotImplementedError("Running multiple repeats of multiple "
                                        "splits in one run is not supported.")
            num_iterations = len(cfg.run_multiple_splits)
            seeds = [cfg.seed] * num_iterations
            split_indices = cfg.run_multiple_splits
            run_ids = split_indices
        return run_ids, seeds, split_indices

    # Load cmd line args
    # 解析命令行文件，获取配置文件路径等参数
    args = parse_args()
    use_ddp, rank, local_rank = distributed_settings(args)
    # Load config file
    set_cfg(cfg)
    load_cfg(cfg, args)
    custom_set_out_dir(cfg, args.cfg_file, cfg.name_tag, args.gpu)
    if not use_ddp or rank == 0:
        dump_cfg(cfg)
    if use_ddp:
        dist.barrier()
    # Set Pytorch environment
    torch.set_num_threads(cfg.num_threads)
    # Repeat for multiple experiment runs
    for run_id, seed, split_index in zip(*run_loop_settings()):
        # Set configurations for each run
        if use_ddp:
            cfg.run_dir = os.path.join(cfg.out_dir, str(run_id))
            if rank == 0:
                if cfg.train.auto_resume:
                    os.makedirs(cfg.run_dir, exist_ok=True)
                else:
                    makedirs_rm_exist(cfg.run_dir)
            dist.barrier()
        else:
            custom_set_run_dir(cfg, run_id)

        if not use_ddp or rank == 0:
            setup_printing()
        else:
            logging.root.handlers = []
            logging.basicConfig(level=logging.WARNING, format='%(message)s')

        cfg.dataset.split_index = split_index
        cfg.seed = seed
        cfg.run_id = run_id
        seed_everything(cfg.seed)
        if use_ddp:
            cfg.device = f'cuda:{local_rank}'
            logging.info(f'Select GPU {local_rank} for rank {rank}')
        elif args.gpu == -1:
            auto_select_device(strategy='greedy')
        else:
            logging.info('Select GPU {}'.format(args.gpu))
            if cfg.device == 'auto':
                cfg.device = 'cuda:{}'.format(args.gpu)
        if cfg.pretrained.dir:
            cfg = load_pretrained_model_cfg(cfg) # 加载预训练模型的配置文件，并将其与当前配置进行合并，得到一个新的配置对象cfg。这个函数会根据预训练模型的配置文件中的参数来更新当前配置对象cfg中的相关参数，以确保在微调过程中使用与预训练模型相兼容的配置。
        logging.info(f"[*] Run ID {run_id}: seed={cfg.seed}, "
                     f"split_index={cfg.dataset.split_index}")
        logging.info(f"    Starting now: {datetime.datetime.now()}")
        # Set machine learning pipeline
        loaders, dataset = create_loader(returnDataset=True)
        loggers = create_logger()
        model = create_model(dataset=dataset)
        if cfg.pretrained.dir:
            model = init_model_from_pretrained(
                model, cfg.pretrained.dir, cfg.pretrained.freeze_main,
                cfg.pretrained.reset_prediction_head, seed=cfg.seed
            )
        if use_ddp:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                        find_unused_parameters=True)
        optimizer = create_optimizer(model.named_parameters(), #model.named_parameters(),
                                     new_optimizer_config(cfg))
        scheduler = create_scheduler(optimizer, new_scheduler_config(cfg))
        # Print model info
        logging.info(model)
        logging.info(cfg)
        cfg.params = params_count(model)
        logging.info('Num parameters: %s', cfg.params)
        # Start training
        if cfg.train.mode == 'standard':
            # if cfg.wandb.use:
            #     logging.warning("[W] WandB logging is not supported with the "
            #                     "default train.mode, set it to `custom`")
            # datamodule = GraphGymDataModule()
            # train(model, datamodule, logger=True)
            pass
        else:
            train_dict[cfg.train.mode](loggers, loaders, model, optimizer,
                                       scheduler)
        if use_ddp:
            dist.barrier()
    # Aggregate results from different seeds
    if not use_ddp or rank == 0:
        try:
            agg_runs(cfg.out_dir, cfg.metric_best)
        except Exception as e:
            logging.info(f"Failed when trying to aggregate multiple runs: {e}")
    # When being launched in batch mode, mark a yaml as done
    if args.mark_done and (not use_ddp or rank == 0):
        os.rename(args.cfg_file, f'{args.cfg_file}_done')
    logging.info(f"[*] All done: {datetime.datetime.now()}")

    if use_ddp and dist.is_initialized():
        dist.destroy_process_group()

if __name__ == '__main__':
    run()