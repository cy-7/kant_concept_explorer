# Kant's Conceptual Universe

一个用于分析和可视化康德三大批判中核心哲学概念语义演变的Streamlit Web应用。

## 项目概述

本项目通过Word2Vec模型分析康德的三大批判作品：
- 《纯粹理性批判》(Critique of Pure Reason, KrV)
- 《实践理性批判》(Critique of Practical Reason, KpV)  
- 《判断力批判》(Critique of Judgment, KU)

## 项目结构

```
kant_concept_explorer/
├── data/
│   ├── .gitkeep  # 用户将在此处放入kant_krv.txt、kant_kpv.txt、kant_ku.txt
├── models/
│   ├── .gitkeep  # 训练好的模型将保存这里
│   ├── train_models.py  # 脚本：用于预处理文本和训练模型
├── app.py  # 脚本：Streamlit Web应用主入口
├── requirements.txt  # 项目所有依赖
└── README.md  # 项目说明文档
```

## 安装和运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

将康德的三大批判文本文件放入`data/`目录：
- `kant_krv.txt` - 纯粹理性批判
- `kant_kpv.txt` - 实践理性批判
- `kant_ku.txt` - 判断力批判

### 3. 训练模型

运行训练脚本：

```bash
python train_models.py
```

这将：
- 自动下载NLTK资源
- 预处理三个文本文件
- 为每个文本训练独立的Word2Vec模型
- 将模型保存到`models/`目录

### 4. 启动Web应用

```bash
streamlit run app.py
```

## 功能特性

### 1. 概念邻域浏览器 (Concept Neighborhood Explorer)
- 探索特定概念在文本中的语义相似词
- 可调整显示相似词的数量
- 支持预置的哲学核心概念

### 2. 语义漂移量化器 (Semantic Drift Quantifier)
- 比较同一概念在不同批判中的语义变化
- 使用Jaccard相似度量化语义漂移
- 支持跨文本的概念演变分析

### 3. 概念星空图 (Conceptual Constellation)
- 使用t-SNE降维技术可视化词汇语义空间
- 语义相近的词汇会聚集在一起
- 可交互的2D概念地图

## 技术栈

- **Streamlit**: Web应用框架
- **Gensim**: Word2Vec模型训练
- **NLTK**: 自然语言处理
- **scikit-learn**: t-SNE降维
- **Plotly**: 交互式可视化
- **Pandas**: 数据处理

## 使用说明

1. 确保已按照上述步骤完成安装和数据准备
2. 运行`train_models.py`训练模型
3. 启动Streamlit应用
4. 在侧边栏选择要分析的批判作品
5. 使用三个标签页探索不同的分析功能

## 注意事项

- 首次运行时会自动下载NLTK资源
- 模型训练可能需要几分钟时间
- t-SNE计算可能需要较长时间，请耐心等待
- 确保文本文件为UTF-8编码
- 建议使用英文译本以获得最佳效果


