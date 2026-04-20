运行里的脚本需要：按照./envs/的方法配置环境。


配好环境后，打开conda环境后，使用which python获得配置成功环境的解释器路径，保存该路径。
which python : /home/brilliant-tangerine/miniconda3/envs/H2GB/bin/python
再在想要跑的run脚本中找到PYTHON_BIN配置，将其改为/home/brilliant-tangerine/miniconda3/envs/H2GB/bin/python（例子）。
之后运行：bash 脚本 配置yaml文件 num_GPU
（例：bash ./run/run_ogbn-arxiv/run_ddp-ogbn-arxiv-graphormer-slim.sh configs/ogbn-arxiv/ogbn-arxiv-slim-graphormer.yaml 4）