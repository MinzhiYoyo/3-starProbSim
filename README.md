# 自走棋追三星概率仿真

## 运行方式

在 `code` 目录下运行：

```bash
python main.py --method mc -p 0.3 -n 12 -N 300 -m 3 -i 2
```

输出会写入：

```
output/<YYYYmmdd_HHMMSS>/
```

## 参数说明

- `--rand`：随机数种子（默认 0，仅 MC 影响结果）
- `--method`：`binom | markov | mc | dp`
- `-p`：该费用层刷新概率，推荐输入 0~1 小数；若输入 >1，会自动按百分数除以 100
- `-n`：目标棋子卡池剩余数量
- `-N`：该费用层卡池剩余总数量
- `-m`：还需要目标棋子数量
- `-i`：棋子费用（1/2/3），用于购买费用计算
- `--max`：最大刷新次数（默认 100）
- `--trials`：蒙特卡罗试验次数（默认 100000，仅 `mc` 生效）
- `--GPU`：启用 GPU（启用后会断言 CUDA 可用）

固定设定：

- 商店格子数：5
- 刷新费用：2
- 购买费用：等于 `-i`

## 输出文件

每次运行都会生成一个新的时间戳文件夹，包含：

- `prob_vs_refresh.csv`：成功概率随刷新次数变化
  - 列：`refreshes, p_success`
- `prob_vs_cost.csv`：成功概率随消耗费用变化
  - 费用定义：`budget = buy_cost*m + refresh_cost*refreshes`
  - 列：`budget, max_refreshes, p_success`
- `metadata.csv`：输入参数与环境信息（含中文备注列）
  - 列：`key, value, note_cn`
- `results.csv`：统计结果（含中文备注列）
  - 列：`key, value, note_cn`
- `run.json`：元数据与结果的汇总 JSON

