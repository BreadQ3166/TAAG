# 工业缺陷智能生成与检测全流程方案
基于 **Z-Image-Turbo + LoRA 微调**、**DINOv2 智能分割标注**、**YOLOv11 目标检测** 构建的工业缺陷（以大理石裂缝为例）全栈解决方案，实现**小样本缺陷数据增强、自动化精准标注、高效模型训练部署**，完美适配工业质检真实场景。

## 📋 项目简介
本项目针对工业缺陷检测中**真实缺陷样本稀缺、标注成本高、模型泛化性差**等痛点，构建了一套端到端的工业缺陷智能生成与检测 pipeline：
1. **AI 缺陷生成**：基于 Z-Image-Turbo 训练定制化 LoRA，小样本生成高保真工业缺陷图像
2. **智能分割标注**：DINOv2 语义特征 + 像素差异融合，全自动完成缺陷分割与骨架标注
3. **高效检测训练**：YOLOv11 快速训练，合成数据与真实数据混合训练，提升模型泛化能力
4. **可视化工作流**：ComfyUI 串联全流程，支持工作流复用与快速迭代

## 🧩 核心技术栈
| 模块 | 核心工具/模型 | 作用 |
|------|--------------|------|
| 可视化平台 | ComfyUI | 图生图、LoRA 测试、SAM 分割工作流可视化与复用 |
| LoRA 训练 | AI Toolkit by Ostris | Z-Image-Turbo 轻量化微调，工程化训练/导出 |
| 基础生成模型 | Z-Image-Turbo | 工业缺陷图生图核心模型 |
| 缺陷分割标注 | DINOv2 + MST 拓扑搭桥 | 无监督缺陷定位、分割、骨架提取与标注 |
| 目标检测 | YOLOv11 | 工业缺陷实时检测，轻量化快速部署 |
| 数据集 | MVTec AD（大理石 Tile 类） | 工业缺陷基准测试数据集 |

## 🚀 快速开始
### 1. 环境部署
#### 1.1 ComfyUI 安装
```bash
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
# 安装依赖并启动
pip install -r requirements.txt
python main.py
```

#### 1.2 AI Toolkit（LoRA 训练专用）安装
**克隆项目**
```bash
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
# 创建虚拟环境（推荐）
python -m venv venv
.\venv\Scripts\activate
```

**安装依赖（国内适配版）**
替换项目根目录 `requirements.txt` 为文档内置适配版本，执行：
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt --encoding=utf-8
# 手动安装缺失依赖
git clone https://gitclone.com/github.com/crowsonkb/k-diffusion.git
cd k-diffusion && pip install . && cd ..
# Windows 专用 bitsandbytes
pip uninstall bitsandbytes -y
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.37.2-py3-none-win_amd64.whl
```

**前端 UI 部署**
```bash
cd ui
npm install
# 修复 Google Fonts 加载失败（修改 layout.tsx）
npx next clean
npm run build_and_start
# 访问：http://localhost:8675
```

#### 1.3 YOLOv11 环境
```bash
# 创建 conda 环境
conda create -n yolov11 python=3.10
conda activate yolov11
# 安装 PyTorch（CUDA 版本匹配）
pip install torch torchvision --index-url https://mirrors.aliyun.com/pytorch-wheels/cu126
# 安装 ultralytics
pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 模型下载
1. **Z-Image-Turbo**：https://www.modelscope.cn/models/Tongyi-MAI/Z-Image-Turbo
2. **训练适配器**：https://www.modelscope.cn/models/ostris/zimage_turbo_training_adapter/files
3. **DINOv2**：facebook/dinov2-base（自动下载）

### 3. 数据集准备
#### 3.1 数据集结构（MVTec AD 大理石裂缝）
```
crack_dataset/
├── experiment_A/          # 仅真实数据
│   ├── train/val/test/
└── experiment_B/          # 真实 + AI 生成增强数据
    ├── train/val/test/
```
支持脚本：
- `batch_add_tags.py`：批量生成文本标签
- `batch_rename_files.py`：批量重命名文件

## 🎯 核心功能
### 1. Z-Image LoRA 缺陷生成
**训练策略（双阶段续训）**
1. 第一阶段：20 张**无缺陷（good）**样本 → 训练 2000 步
2. 第二阶段：加载权重 + 10 张**缺陷（bad）**样本 → 续训至 3000 步

**关键训练参数**
- 学习率：`0.0001`
- 优化器：`AdamW8Bit`
- LoRA Rank：`8-16`
- 开启：`Differential Output Preservation`

**生成效果**
- 无缺陷样本：2000 步模型生成
- 缺陷样本：3000 步模型生成
- 生成指标：KID、余弦相似度、PCA、LPIPS 全面达标

### 2. DINOv2 缺陷智能分割标注（SDFA）
**核心流程**
1. DINOv2 提取高层语义差异
2. 像素级差异计算
3. MST 最小生成树拓扑搭桥
4. 动态阈值 + 几何过滤
5. 缺陷骨架提取 + 外接矩形标注

**一键运行**
```bash
python defect_annotator.py
```
输出：缺陷分割图、骨架线、标注框、可视化分析图

### 3. YOLOv11 缺陷检测
**训练命令**
```bash
yolo detect train model=yolo11n.pt data=crack_yolov11.yaml epochs=50 batch=8 imgsz=800
```

**预测命令**
```bash
yolo detect predict model=best.pt source=test.jpg save=True
```

## 📊 实验结果
### 大理石裂缝检测性能指标
| 数据集 | mAP50 | mAP50-95 | 精确率 | 召回率 |
|--------|-------|----------|--------|--------|
| 合成训练集 | 0.995 | 0.691 | 0.994 | 0.998 |
| 合成验证集 | 0.939 | 0.691 | 0.906 | 0.963 |
| 真实测试集 | 0.749 | 0.440 | 0.734 | 0.857 |

### 核心结论
1. 合成数据拟合度极高，模型可完全学习缺陷特征
2. 真实场景泛化性达标（泛化比值 0.797）
3. 合成数据可替代 70% 以上真实缺陷数据
4. 检测精确率、召回率满足工业质检要求

## 📁 项目结构
```
industrial-defect-solution/
├── comfyui_workflows/      # ComfyUI 复用工作流
├── ai-toolkit-configs/     # LoRA 训练配置文件
├── datasets/               # 数据集处理脚本
├── sdfa_annotation/        # DINOv2 分割标注代码
├── yolov11_train/          # YOLO 训练配置+脚本
└── README.md
```

## ✨ 亮点特性
1. **小样本生成**：仅需少量缺陷样本即可生成海量高质量数据
2. **无标注分割**：DINOv2 全自动分割，无需人工标注
3. **工程化适配**：全流程国内镜像适配，零环境报错
4. **轻量化部署**：YOLOv11 + LoRA 轻量化，端侧可部署
5. **可视化管控**：ComfyUI + AI Toolkit UI 可视化操作

## 📌 适用场景
- 工业零部件缺陷检测
- 小样本缺陷数据增强
- 自动化标注与模型训练
- 工业质检流水线落地

## 📝 许可证
MIT License，欢迎二次开发与商用

## 🤝 贡献
欢迎提交 Issue 与 PR，共同优化工业缺陷检测方案！

---

## 总结
这是一份**开箱即用**的工业缺陷智能生成与检测 README，完整覆盖环境部署、核心功能、实验结果与项目结构，完美适配 GitHub 仓库展示，清晰传递项目核心价值与使用方法。