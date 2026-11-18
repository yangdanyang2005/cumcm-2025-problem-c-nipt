


# 文件结构
为了确保所有脚本能够正确运行，请按照以下结构组织您的文件和文件夹。项目根目录应包含所有 `.py` 脚本，以及用于存放数据和结果的子文件夹。
```
.
├── 1.1_线性相关性检验.py
├── 1.2_全部变量的GAM.py
├── 1.3_backwards_AIC_GAM.py
├── 1.4_最终筛选出来的变量的GAM.py
├── 1.5_对GAM产生的模型交叉验证.py
├── 2.py
├── 3.py
├── 4.py
│
├── data/
│   ├── 1_man.xlsx
│   ├── 2_man.xlsx
│   ├── 3_man.xlsx
│   └── 4_woman.xlsx
│
├── 1_res/
│   └── (由 1.x 系列脚本生成的图表、模型摘要和结果文件)
├── 2_res/
│   └── (由 2.py 脚本生成的图表和结果文件)
├── 3_res/
│   └── (由 3.py 脚本生成的图表和结果文件)
├── 4_res/
│   └── (由 4.py 脚本生成的图表、模型文件和解释性报告)
│
├── log.txt           (所有输出的日志文件)
│ 
└── README.md         (本项目说明文件)
```
- 根目录: 存放所有 `.py` 执行脚本。

- data/ 文件夹: 存放所有原始数据文件（.xlsx 格式）。脚本会从此文件夹中读取数据。

- *_res/ 文件夹: 脚本会自动创建这些文件夹，用于存放运行过程中生成的图片、数据、模型摘要和模型文件。例如，1_res/ 文件夹会存放所有由 1.x 系列脚本产生的结果。

# 环境与安装
本项目基于 Python 3 编写。为了运行所有脚本，您需要安装一些第三方库。

## 推荐方法：使用 requirements.txt
在您的项目根目录下，创建一个名为 requirements.txt 的文件，并将以下内容复制进去：


```
pandas
numpy
matplotlib
seaborn
scipy
statsmodels
pygam
scikit-learn
joblib
openpyxl
```
打开终端（或命令行），进入项目根目录，然后运行以下命令来安装所有依赖：

```
pip install -r requirements.txt
```

## 备选方法：手动安装
如果您不想使用 requirements.txt 文件，也可以直接在终端中运行以下命令一次性安装所有库：

```
pip install pandas numpy matplotlib seaborn scipy statsmodels pygam scikit-learn joblib openpyxl
```

注意:
- openpyxl 是 pandas 在读写 Excel (.xlsx) 文件时需要用到的库。
scikit-learn 是 sklearn 库的安装包名。
部分脚本中包含中文绘图设置（如 plt.rcParams['font.sans-serif'] = ['SimHei']），请确保您的系统中已安装 SimHei (黑体) 或其他支持中文的字体，否则图表中的中文可能会显示为方块。

# 如何运行
- 准备数据: 将您的原始数据文件（如 1_man.xlsx 等）放入 data/ 文件夹中。
- 安装依赖: 按照上一节的说明安装所有必需的Python库。
- 依次执行脚本: 建议按照文件名的数字顺序执行脚本，因为后面的脚本可能依赖于前面脚本产生的结果或模型结构。先运行 1.1_... 到 1.5_... 系列脚本，再独立运行 2.py, 3.py, 4.py。
- 查看结果: 脚本运行成功后，所有输出文件（包括图表、CSV文件和文本报告）都将保存在相应的 *_res/ 文件夹中。