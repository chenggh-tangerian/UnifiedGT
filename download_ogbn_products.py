#!/usr/bin/env python3
# save as: download_ogbn_products.py

import argparse
import builtins
import os
from pathlib import Path

from ogb.nodeproppred import PygNodePropPredDataset


def ensure_symlink(link_path: Path, target_path: Path):
    target_path.mkdir(parents=True, exist_ok=True)

    if link_path.exists() or link_path.is_symlink():
        if link_path.is_symlink():
            current = link_path.resolve()
            if current != target_path.resolve():
                link_path.unlink()
                link_path.symlink_to(target_path, target_is_directory=True)
        elif link_path.is_dir():
            raise RuntimeError(
                f"{link_path} 是真实目录，不是软链接。请先手动迁移后再删除/改名该目录。"
            )
        else:
            raise RuntimeError(f"{link_path} 已存在且不是目录/软链接，请先手动处理。")
    else:
        link_path.symlink_to(target_path, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/home/chenggh/work-2026/unifiedGT")
    parser.add_argument("--data-real-dir", default="/home/hdd/chenggh/h2gb_data")
    parser.add_argument("--dataset", default="ogbn-products")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    data_real_dir = Path(args.data_real_dir).resolve()
    data_link = project_root / "data"

    print(f"[INFO] project_root = {project_root}")
    print(f"[INFO] data_real_dir = {data_real_dir}")
    print(f"[INFO] data_link = {data_link}")

    ensure_symlink(data_link, data_real_dir)
    print(f"[OK] symlink: {data_link} -> {data_link.resolve()}")

    # 自动回答 OGB 的下载确认提示（1.38GB）
    old_input = builtins.input
    builtins.input = lambda prompt="": "y"
    try:
        dataset = PygNodePropPredDataset(name=args.dataset, root=str(data_link))
    finally:
        builtins.input = old_input

    data = dataset[0]
    split = dataset.get_idx_split()

    print("[OK] Download/Load finished")
    print(f"dataset={args.dataset}")
    print(f"num_graphs={len(dataset)}")
    print(f"num_nodes={data.num_nodes}")
    print(f"num_edges={data.edge_index.size(1)}")
    print(f"num_features={data.x.size(1)}")
    print(f"num_classes={dataset.num_classes}")
    print(f"split_sizes: train={split['train'].numel()}, valid={split['valid'].numel()}, test={split['test'].numel()}")


if __name__ == "__main__":
    main()