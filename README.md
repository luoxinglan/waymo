# waymo · Waymo Open Dataset 运动轨迹处理与可视化

面向 [Waymo Open Dataset](https://waymo.com/open/) Motion 场景（TFRecord / `tf.Example`）的数据处理脚本与 Notebook：解析场景特征、筛选交互车辆、可视化过去/当前/未来轨迹动画，并尝试提取筛选后的 TFRecord 数据（用于课题组数据处理）。

## 主要功能

- **TFRecord / tf.Example 解析**：按 Motion 场景特征模板解析 `state/past`（10 步）、`state/current`、`state/future`（80 步）、`roadgraph_samples`（30000 个地图点）与交通灯状态等字段。
- **交互对象筛选**：根据 `state/type`（Vehicle / Pedestrian / Cyclist / Other）、`state/is_sdc`（主车）与 `state/objects_of_interest`（与主车交互的车辆）区分并筛选目标。
- **轨迹动画可视化**：将主车、交互车辆、其他类型参与者用不同颜色/标记绘制，按 past → current → future 拼接为动画并保存为 mp4（`./video/animation.mp4`）。
- **数据提取工具（实验性）**：`data_extract.py` 提供 `extract_and_filter_data()` / `create_tfrecord()`，筛选过去/当前/未来全部有效且属于 `objects_of_interest` 的代理，并写入新的 TFRecord。

## 环境依赖

- Python 3.8–3.10（推荐，与 TensorFlow 2.12 匹配）
- 依赖见 `requirements.txt`：`tensorflow~=2.12.0`、`numpy~=1.23.0`、`matplotlib`、`pandas`、`seaborn`、`protobuf~=3.20.3` 等
- Waymo 官方包（Notebook 中已给出）：

```bash
pip install waymo-open-dataset-tf-2-12-0==1.6.4
```

## 数据准备

从 [Waymo Open Dataset](https://waymo.com/open/) 下载 Motion 场景 TFRecord 文件，放到 `data/` 目录下，例如：

```text
data/uncompressed_tf_example_training_training_tfexample.tfrecord-00000-of-01000
```

Notebook 与 `Visualize_TF_Example_sample.py` 中的 `FILENAME` 已改为相对路径 `data/...`，按实际文件名修改即可。

## 使用方式

```bash
jupyter notebook tutorial_motion-CopyMY.ipynb
```

按顺序执行：

1. 安装依赖、读取 `FILENAME` 指定的 TFRecord；
2. 查看 `state/objects_of_interest`、`state/is_sdc` 等字段，确定交互车辆与主车；
3. 运行可视化函数，得到各时间步图像序列与动画；
4. 将动画保存为 `./video/animation.mp4`（需系统安装 ffmpeg）。

其他脚本：

- `main.py`：读取单个场景并显示相机图像的最小示例。
- `Visualize_TF_Example_sample.py`：早期的单场景轨迹可视化脚本。
- `scripts/search_availible_GPU.py` / `scripts/version_of_tensorflow.py`：环境检查小脚本。
- `data_extract.py`：数据筛选与 TFRecord 导出工具函数。

## 目录结构

```text
waymo/
├── tutorial_motion-CopyMY.ipynb   # 核心 Notebook：解析、可视化、动画与数据提取
├── data_extract.py                # 交互车辆筛选 + 导出 TFRecord（实验性）
├── main.py                        # 单帧相机图像显示示例
├── Visualize_TF_Example_sample.py # 早期轨迹可视化脚本
├── scripts/                       # 环境检查小脚本
├── requirements.txt
└── README.md
```

## 已知限制与后续可优化项

- Notebook 中「将提取的数据写入新的 tf 文件」部分尚不完善（原注释标注“还跑不了”），`data_extract.py` 也尚未接入 Notebook 主流程。
- 当前一次只处理首个样本（`next(dataset.as_numpy_iterator())`），后续可改为批量遍历多个 TFRecord 分片。
- Notebook 中有较多调试输出与重复定义，后续可整理为可复用的 Python 模块（解析、筛选、可视化、导出）并补充测试。
- 数据集文件较大且不入库，需自行下载。
