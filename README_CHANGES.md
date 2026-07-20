# 项目改动总结

## 项目背景
该项目基于 Ultralytics YOLO11 框架进行开发，但在模型结构和训练配置上做了自定义改动。主要目标是针对自定义数据集（如 KITTI3）训练改进后的 YOLO11 版本。

## 主要改动点

### 1. 自定义模型配置
- 新增自定义模型配置文件：
  - `ultralytics/cfg/models/11/yolo11-NewModule-C3k2_EAB.yaml`
- 相比标准 `ultralytics/cfg/models/11/yolo11.yaml`，该配置引入了如下修改：
  - 在 backbone 中用 `NewModule` 替换部分 `Conv` 层
  - 在 head 中用 `C3k2_EAB` 替换部分 `C3k2` 层
  - 保留 YOLO11 的 P3/P4/P5 检测头结构，但在特征融合路径上使用了新模块

### 2. 新增/改写模块实现
- 修改文件：`ultralytics/nn/modules/block.py`
- 新增或改写的模块包括：
  - `NewModule`
  - `AttentionModule`
  - `C3k_EA`
  - `C3k2_EAB`
- 这些模块的特点：
  - 多尺度卷积结构
  - 通道注意力机制
  - EABlock 激活/注意力增强结构
  - 替代标准 YOLO11 中的普通卷积和 C3k2 模块

### 3. 训练脚本
- 项目训练入口：`train.py`
- 主要配置：
  - 使用自定义模型配置 `yolo11-NewModule-C3k2_EAB.yaml`
  - 数据集配置文件：`KITTI3/KITTI3.yaml`
  - 训练命令示例：
    - `imgsz=640`
    - `epochs=200`
    - `batch=32`
    - `device=0`
    - `optimizer="SGD"`
    - `workers=12`

## 相关文件路径
- 自定义模型配置：
  - `ultralytics/cfg/models/11/yolo11-NewModule-C3k2_EAB.yaml`
- 原始标准 YOLO11 模型配置：
  - `ultralytics/cfg/models/11/yolo11.yaml`
- 自定义模块实现：
  - `ultralytics/nn/modules/block.py`
- 训练脚本：
  - `train.py`
- 数据集配置：
  - `KITTI3/KITTI3.yaml`

## 总结
这个项目不是完全重新实现 YOLO11，而是在 YOLO11 基础上进行了结构增强和自定义模块替换。核心改动集中在模型配置和模块实现上，训练脚本则直接调用了自定义配置并针对 KITTI3 数据集进行了训练设置。
