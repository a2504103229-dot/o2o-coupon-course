# O2O 优惠券核销预测

本项目是《机器学习》课程实践，基于阿里天池 O2O 优惠券使用预测数据，预测用户领取优惠券后是否会在 15 天内核销。

## 当前进度

- [x] 建立独立项目目录
- [x] 创建 Python 虚拟环境
- [x] 读取并检查三个原始文件的行数、字段和缺失值
- [x] 构造并核对线下领券记录的 15 天核销标签
- [x] 按作者原时间窗口划分并核验训练、验证、测试样本及历史记录
- [x] 生成并核验优惠券与领券时间的基础特征（8列）
- [x] 从对应history统计并合并用户历史特征（13列）
- [x] 从对应history统计并合并商户与用户–商户交互特征（各9列）
- [x] 仅用训练特征确定缺失填补规则，完成三组输入的填补与星期编码（尚未训练模型）
- [x] 仅用训练集标准化37个数值列，保留40个二元列（尚未训练模型）
- [ ] 建立逻辑回归基准模型
- [ ] 完成特征工程与模型比较
- [ ] 整理实验结果、报告和汇报材料

## 目录结构

```text
O2O/
├── data/
│   ├── raw/          # 原始 CSV，不提交到 Git
│   └── processed/    # 清洗、标签和特征数据，不提交到 Git
├── outputs/
│   ├── figures/      # 图表
│   └── tables/       # 实验结果表
├── src/              # 项目源代码
├── tests/            # 关键数据规则与函数测试
├── .gitignore
├── README.md
└── requirements.txt
```

## 数据文件

原始数据来自阿里天池“天池新人实战赛：O2O 优惠券使用预测”。项目需要以下三个文件：

```text
ccf_offline_stage1_train.csv
ccf_online_stage1_train.csv
ccf_offline_stage1_test_revised.csv
```

为避免重复占用空间，初始化阶段没有复制约 530 MB 的原始数据，也没有修改参考仓库。后续数据读取程序将通过配置指向原始数据目录，或由使用者自行将文件放入 `data/raw/`。

当前默认数据目录为：

```text
D:\O2O-Coupon-Usage-Forecast-master\O2O_data
```

如需在其他计算机或目录中运行，可设置环境变量覆盖默认位置：

```powershell
$env:O2O_DATA_DIR = "D:\path\to\O2O_data"
```

安装环境后，可以只读抽样检查三个文件。该命令默认仅从每个文件读取 1,000 行，不会修改数据：

```powershell
python -m src.check_data --rows 1000
```

### 分块读取

`src/data_loader.py` 保留了原有 `load_*()` 完整读取函数，并增加三个分块接口：

- `iter_offline_train()`：线下训练数据。
- `iter_online_train()`：线上训练数据。
- `iter_offline_test()`：线下测试数据。

默认每块最多 100,000 行。`chunksize` 指定每块大小，`nrows` 指定整个读取过程的总行数上限；不传 `nrows` 时遍历整个文件。完整读取和分块读取使用相同的字段名、类型和缺失值规则。

使用示例：

```python
from src.data_loader import iter_online_train

total_rows = 0
for chunk in iter_online_train(chunksize=100_000):
    total_rows += len(chunk)
    del chunk
print(total_rows)
```

检查脚本也使用分块方式累计行数和各列缺失数，默认仍只检查前 1,000 行。以后可以明确选择扫描范围：

```powershell
# 每个文件最多读取 1,000 行，每块最多 200 行。
python -m src.check_data --rows 1000 --chunksize 200

# 扫描三个文件的全部记录，每块最多 100,000 行。
python -m src.check_data --all --chunksize 100000
```

只在循环中累计需要的统计结果；不要使用 `list(iter_online_train())` 或将所有块重新拼接，否则仍会把全部数据保留在内存中。文件在正常遍历完成后关闭。如果提前退出遍历，请使用 `contextlib.closing` 包裹迭代器，确保及时关闭文件。

## 构造线下核销标签

在项目根目录执行：

```powershell
python -m src.label --chunksize 100000
```

`src/label.py` 按块读取线下训练表，筛选 `coupon_id` 和 `date_received` 均非缺失的记录；领券当天至第 15 天（含）消费标为 `1`，没有消费日期或超过 15 天消费标为 `0`。日期按日历计算，原始日期字段保持原格式。不进行去重或特征填补。无法解析的日期或消费早于领券的记录会使程序停止，避免生成错误标签。

派生结果保存为 `data/processed/offline_train_labeled.csv`，带有七个原字段的表头以及新增的 `label` 列，缺失标记仍写成 `null`。原始 CSV 不会被修改，无券记录仍留在原始表中供后续历史特征计算。输出已存在时程序拒绝覆盖；全部块成功后才生成最终文件。

已完成完整运行，并独立对照原始记录逐条验证保存结果：

| 项目 | 数量 |
|---|---:|
| 原始线下记录 | 1,754,884 |
| 保留的领券样本 | 1,053,282 |
| 未进入标签表的记录 | 701,602 |
| 正样本 `label=1` | 64,395 |
| 负样本 `label=0` | 988,887 |
| 负样本中无消费日期 | 977,900 |
| 负样本中超过 15 天消费 | 10,987 |

正样本比例约为 6.11%，输出文件约为 45.53 MiB。未进入标签表的记录没有从原始数据中删除。数值字段保存时可能改变文本表示（例如距离 `0` 写为 `0.0`），数值含义不变。

该标签文件本身仅保存原字段和标签，特征工程结果另存。消费日期仅用于生成标签，不能直接作为预测特征。标签反映到 2016-06-30 为止的观察结果；本文件最晚领券日期为 2016-06-15，具有完整的 15 天观察期。当前先复现作者的原始窗口，严格模拟实际预测时还需另行处理标签在预测时点是否已可观察的问题。

边界与输出测试：

```powershell
python -m pytest tests/test_label.py -q
```

## 按作者原窗口划分

```powershell
python -m src.split_data --chunksize 100000
```

所有日期均为 2016 年，窗口包含起止两天，训练领券截止日期保留作者的 5 月 14 日：

| 数据组 | 用途 | 历史窗口 | 样本的领券日期窗口 |
|---|---|---|---|
| dataset1 | 训练 | 1月1日～4月13日 | 4月14日～5月14日 |
| dataset2 | 验证 | 2月1日～5月14日 | 5月15日～6月15日 |
| dataset3 | 测试 | 3月15日～6月30日 | 7月1日～7月31日 |

`src/split_data.py` 从已生成的标签文件筛选 dataset1/2 样本，保留现有标签；dataset3 样本来自官方测试文件，没有消费日期和标签。用于计算特征的历史数据来自原始线下训练表，按作者 `code/wepon/season one/extract_feature.py` 第 60～64 行的条件选取：有消费日期时按消费日期是否落入窗口判断，没有消费日期时才按领券日期判断。包括无券普通消费记录，不做去重或填补。历史窗口允许重叠。

输出目录为 `data/processed/splits/`：

```text
dataset1_samples.csv   # 训练样本：七个原字段 + label
dataset1_history.csv   # 训练组对应的原始历史记录：七列
dataset2_samples.csv   # 验证样本：七个原字段 + label
dataset2_history.csv   # 验证组对应的原始历史记录：七列
dataset3_samples.csv   # 官方测试样本：六列，无 label
dataset3_history.csv   # 测试组对应的原始历史记录：七列
summary.csv            # 窗口、样本数、正负样本数、历史记录数
```

已完成完整运行，数量如下：

| 数据组 | 样本数 | 正样本 | 负样本 | 历史记录数 |
|---|---:|---:|---:|---:|
| dataset1：训练 | 137,167 | 9,073 | 128,094 | 995,240 |
| dataset2：验证 | 258,446 | 23,294 | 235,152 | 812,779 |
| dataset3：测试 | 113,640 | 无公开标签 | 无公开标签 | 1,036,975 |

作者脚本注释将 dataset1 写为 138,303 条；当前本地原始 CSV 按其实际代码条件 `20160414 <= date_received <= 20160514` 筛选得到 137,167 条。程序未调整窗口来凑注释数量，也未去重。已用独立的标准库 CSV 程序对照原始文件逐条核验六个输出：遗漏、额外记录、字段变化、标签错误均为 0，原有重复记录和记录顺序均保留。原始线下训练文件、原始测试文件和标签文件的运行前后 SHA256 校验值一致。

CSV 都带表头，缺失写成 `null`。原始文件和已有标签文件仅被读取。输出目录已存在时拒绝覆盖，全部文件生成成功后才发布目录。这些划分文件保持原始样本及对应历史流水，特征结果另存，目前尚未训练模型。不要用 Excel 保存这些 CSV，以免时间格式自动转换或超过行数上限后截断。

这是一套作者竞赛方案的复现划分，不是严格模拟 5 月 15 日开始预测的无泄漏验证：dataset1 末尾样本的标签可能需要观察到 5 月 29 日，作者的历史筛选也依据完整数据中的消费状态。严格时间回测将作为单独的拓展实验，不在当前阶段修改作者窗口。

```powershell
python -m pytest tests/test_label.py tests/test_split_data.py -q
```

## 第一组特征：优惠券与领券时间

```powershell
python -m src.basic_features --chunksize 100000
```

本阶段只读取 `data/processed/splits/dataset1_samples.csv`、`dataset2_samples.csv`、`dataset3_samples.csv`，不读取 history 或线上表。按作者第一赛季的优惠券属性及日历公式，给每条样本增加 8 列：

| 新列 | 含义 | 示例 |
|---|---|---|
| `is_man_jian` | 是否满减，满减为1、直接折扣为0 | `100:20` 得到1 |
| `discount_man` | 满减最低消费门槛 | `100:20` 得到100 |
| `discount_jian` | 满减减免金额 | `100:20` 得到20 |
| `discount_rate_numeric` | 数值折扣，满减按 `1 - 减免/门槛` 计算 | `100:20` 得到0.8；直接折扣 `0.8` 仍为0.8 |
| `day_of_week` | 领券星期，周一1～周日7 | 2016-04-14得到4 |
| `day_of_month` | 领券日是该月第几天 | 2016-04-14得到14 |
| `days_distance` | 领券日期减去本组历史截止日期的日历天数 | dataset1的4月14日减4月13日得到1 |
| `is_weekend` | 领券日是否周六、周日 | 周末为1，其他为0 |

`days_distance` 是天数，和原始的用户–商户距离 `distance` 不同。这里仅使用窗口配置中的历史截止日期，没有读取历史文件。

实现保留原始 `discount_rate` 文本，另加 `discount_rate_numeric`，便于审计；作者是在原列上覆盖，公式相同。直接折扣没有满减门槛或减免金额，对应两列保持缺失，保存为 `null`。不对原始距离做填补。标签、消费日期和编号原样保留供核对，但消费日期、label等不属于模型输入特征；所有新增特征只由折扣和领券日期计算。改变消费日期或标签不会改变这8列。

本节描述这一组基础特征，用户、商户、交互历史特征见后续章节。整批领券统计或星期独热编码尚未实现，也没有训练模型。

结果另存在 `data/processed/features_basic/`：

```text
dataset1_basic.csv  # 训练：137,167行，原8列 + 新8列 = 16列
dataset2_basic.csv  # 验证：258,446行，原8列 + 新8列 = 16列
dataset3_basic.csv  # 测试：113,640行，原6列 + 新8列 = 14列，无消费日期和label
summary.csv        # 三组行数与列数汇总
```

所有509,253条输出已经独立使用标准库的日历与折扣计算逐条核验，原字段、顺序、重复记录、标签均保留，未发现遗漏或多余记录，8列特征无公式差异。三个samples输入文件运行前后SHA256一致。已有输出目录不会被覆盖。

基础特征新增15项本地自动化测试，使用人工小样本验证公式、日期、分块一致性、输入保留和输出保护；和前两阶段合计30项。全量真实数据核验是另外执行的检查。

```powershell
python -m pytest tests -q
```

## 第二组特征：用户历史行为

```powershell
python -m src.user_features --chunksize 100000
```

`src/user_features.py` 分别从 `splits/dataset1_history.csv`、`dataset2_history.csv`、`dataset3_history.csv` 统计各组用户历史行为，在内存中得到一人一行的汇总表，再按 `user_id` 左连接到同组的 `features_basic/dataset*_basic.csv`。各组独立计算，不混用其他组历史，不读取线上数据。

```text
dataset1_history.csv → 按用户汇总 ─┐
                                 ├→ dataset1_with_user.csv
dataset1_basic.csv ───────────────┘
```

dataset2、dataset3同理。只保存三张补好特征的样本表及数量汇总，不另存用户级中间汇总表。

新增13列，计算口径对应作者第一赛季的user related feature部分：

| 新列 | 计算口径 |
|---|---|
| `count_merchant` | 历史消费过的不同商户数量，包括普通消费 |
| `buy_total` | history中消费日期非空的记录数 |
| `buy_use_coupon` | history中消费日期、券ID都非空的记录数 |
| `coupon_received` | history中券ID非空的记录数 |
| `buy_use_coupon_rate` | `buy_use_coupon / buy_total`：历史消费中的用券占比 |
| `user_coupon_transfer_rate` | `buy_use_coupon / coupon_received`：作者口径的历史核销率 |
| `user_min_distance` | 历史用券消费中已知距离的最小值 |
| `user_max_distance` | 同上，最大值 |
| `user_mean_distance` | 同上，均值 |
| `user_median_distance` | 同上，中位数 |
| `avg_user_date_datereceived_gap` | 历史领券日期、消费日期均有值的记录，消费减领券的平均天数 |
| `min_user_date_datereceived_gap` | 同上，最小天数 |
| `max_user_date_datereceived_gap` | 同上，最大天数 |

这里的历史用券消费按作者定义包含超过15天才使用的券；样本 `label` 的“15天内核销”定义没有改变。距离缺失和原始标记-1不参与距离统计。消费过的商户跨块去重，重复消费记录仍计入消费次数；均值由总和/总数计算，中位数由跨块距离频数计算，不能直接平均每块均值或中位数。

已在history出现但没有相应行为的用户，其行为次数为0；比例分母没有观察值时保留缺失。完全不在该组history中的样本用户，左连接后13列均为缺失，样本本身不会被删除。这与作者先按历史用户建表、再左连接的方式一致，当前不额外填补这些缺失。

结果另存在 `data/processed/features_user/`：

| 文件 | 样本行数 | 总列数 | 其中用户特征缺失（对应窗口无该用户）的样本数 |
|---|---:|---:|---:|
| `dataset1_with_user.csv` | 137,167 | 29 | 65,029 |
| `dataset2_with_user.csv` | 258,446 | 29 | 114,547 |
| `dataset3_with_user.csv` | 113,640 | 27 | 12,353 |

另有 `summary.csv` 记录历史记录数、历史用户数、样本数等。原有原始列、基础特征列、标签和顺序均保留；测试组仍没有消费日期和标签。消费日期和label仅供核对，不能直接作为模型输入。

新增12项人工小样本测试，包含跨块聚合、精确中位数、重复商户去重、未见用户、组间独立、合并不增删样本和输出保护；截至该阶段累计42项测试通过。另用Python标准库独立重算对应用户的历史统计，并逐条核验全部509,253条样本的13列，未发现遗漏、额外记录、原字段变化或特征差异。六个basic/history输入文件运行前后SHA256一致。

此目录保存添加用户特征后的中间结果。继续添加商户和用户–商户特征见下一节，目前尚未训练模型。

## 第三、四组特征：商户与用户–商户交互

```powershell
python -m src.merchant_interaction_features --chunksize 100000
```

本阶段一次扫描每组自己的 `splits/dataset*_history.csv`，分别按 `merchant_id` 和 `(user_id, merchant_id)` 汇总，再依次左连接到同组的 `features_user/dataset*_with_user.csv`。保留已有原始字段、8个基础特征、13个用户特征及标签，新增18列。合并不对样本去重，不改变样本顺序，不使用线上数据或预测区间批次统计。

商户特征9列：

| 新列 | 作者口径 |
|---|---|
| `total_sales` | 该商户history中消费日期非空的记录数 |
| `sales_use_coupon` | 消费日期和券ID都非空的记录数 |
| `total_coupon` | 券ID非空的记录数 |
| `merchant_min_distance` | 历史用券消费中已知距离的最小值 |
| `merchant_max_distance` | 同上，最大值 |
| `merchant_mean_distance` | 同上，均值 |
| `merchant_median_distance` | 同上，精确中位数 |
| `merchant_coupon_transfer_rate` | `sales_use_coupon / total_coupon` |
| `coupon_rate` | `sales_use_coupon / total_sales` |

用户–商户交互特征9列，均针对同一个用户和同一个商户的组合：

| 新列 | 作者口径 |
|---|---|
| `user_merchant_buy_total` | 消费日期非空的记录数 |
| `user_merchant_received` | 券ID非空的记录数 |
| `user_merchant_buy_use_coupon` | 消费日期和领券日期都非空的记录数 |
| `user_merchant_any` | 该组合在history中的全部记录数 |
| `user_merchant_buy_common` | 有消费日期但没有券ID的普通消费记录数 |
| `user_merchant_coupon_transfer_rate` | 用券消费次数 / 有券记录数 |
| `user_merchant_coupon_buy_rate` | 用券消费次数 / 消费总次数 |
| `user_merchant_rate` | 消费总次数 / 全部行为记录数 |
| `user_merchant_common_buy_rate` | 普通消费次数 / 消费总次数 |

注意，交互用券消费按作者原代码检查领券日期，而商户用券消费检查券ID；当前保留这个细节。历史核销统计仍不额外限制15天，样本label不变。距离缺失和-1不参与距离统计，中位数按跨块频数精确计算。

缺失处理也按原代码顺序复现：已在历史中出现的商户，其用券消费数和有券记录数可为0，没有消费时 `total_sales` 保留缺失；不存在于历史的新商户，其商户特征全部缺失。交互比例先按观察到的行为计算，没有分母时保持缺失；最终合并后仅 `user_merchant_buy_total`、`user_merchant_received`、`user_merchant_any` 三个计数统一填0。新组合的其他交互列仍缺失，样本不删除。

输出目录 `data/processed/features_offline/`：

```text
dataset1_offline.csv  # 训练：137,167行，47列
dataset2_offline.csv  # 验证：258,446行，47列
dataset3_offline.csv  # 测试：113,640行，45列，无消费日期和label
summary.csv          # 三组样本、历史商户和组合数量等
feature_columns.json # 明确列出后续允许输入模型的40个数值字段
```

40个模型输入字段由原始距离 `distance` 加上8个基础特征、13个用户特征、9个商户特征和9个交互特征组成。保留在CSV中的用户/商户/券编号、原始折扣文本、领券日期、消费日期和label不在模型输入清单中。后续只按清单取特征，label单独作为训练目标；单独的缺失处理和类别编码阶段见下一节。

| 数据组 | 样本数 | 没有该商户历史的样本数 | 没有该用户–商户组合历史的样本数 |
|---|---:|---:|---:|
| dataset1 | 137,167 | 3,666 | 97,074 |
| dataset2 | 258,446 | 2,738 | 187,463 |
| dataset3 | 113,640 | 5 | 75,583 |

新增14项本地自动化测试，累计56项通过。另用标准库独立重算全部历史商户和样本涉及的用户–商户组合，逐条核验509,253条输出的18个新特征；没有发现遗漏、多余记录、已有字段变化或公式差异，六个user/history输入文件运行前后SHA256一致。测试覆盖分块一致性、重复行为保留、无历史的新对象、缺失规则、精确中位数、合并不增删样本和输出保护。

至此，线下基础及三组历史特征已完成，尚未训练模型。作者的预测区间领券统计、线上特征及星期独热编码还未添加，不声称已经完整复现作者的全部方案。下一阶段先建立可评估的线下基准模型。

## 仅处理缺失值和星期编码（不训练模型）

```powershell
python -m src.preprocess --chunksize 100000
```

`src/preprocess.py` 只读取 `features_offline/feature_columns.json` 中列出的40个输入字段，使用 scikit-learn 的变换器专用 `Pipeline` 和 `ColumnTransformer`。只在 dataset1 的输入特征上拟合填补规则，不传入label；dataset2和dataset3只应用已经确定的规则。固定星期类别1～7来自日历定义，不根据验证集、测试集拟合类别。

处理规则：

- 14个计数及满减金额字段：缺失填0；包括用户计数、商户计数、交互计数、`discount_man`、`discount_jian`。已有的真实0保持0。
- 其余数值字段：缺失按训练集该列中位数填补，有值的记录不改动。若某列在训练集完全缺失则保留该列并回退填0，配合缺失指示；当前真实训练集没有这种整列缺失情况。
- 对训练集中出现缺失的31个数值字段，增加 `missingindicator_字段名`，1表示该行原来缺失，0表示原来有值。这样可以区分填成0与本来就是0。
- `day_of_week` 的1列替换成周一～周日7列独热编码，每行只有1列为1。原始字段必须在1～7范围内，异常或缺失星期会报错，不随意修正。

因此40列变为 `40 - 1 + 7 + 31 = 77` 列。这里不是再增加历史统计，也不修改原始数据或features_offline文件。没有训练逻辑回归、树模型或其他分类器，没有预测、调参或评估分数；本阶段也未做标准化。

输出目录 `data/processed/preprocessed/`：

```text
dataset1_preprocessed.csv  # 137,167行 × 77列，只含处理好的模型输入
dataset2_preprocessed.csv  # 258,446行 × 77列，只含处理好的模型输入
dataset3_preprocessed.csv  # 113,640行 × 77列，只含处理好的模型输入
preprocessor.joblib        # 已确定填补/编码规则的变换器，不是分类模型
metadata.json              # 输入/输出列名、来源校验值、版本、填补规则及未训练声明
imputation_rules.csv       # 每列的策略、训练填补值、训练缺失数量、是否有缺失标记
summary.csv                # 行数、处理前后缺失单元格数等
```

这三份新CSV不含编号、日期或label，都是纯输入矩阵。训练和验证的原有标签仍在同组的 `features_offline/dataset1_offline.csv`、`dataset2_offline.csv`，与新矩阵逐行对应。以后训练时从原文件单独读取label即可，不重新生成标签；测试集仍无公开标签。输出目录存在时拒绝覆盖。

| 数据组 | 行数（未改变） | 输入列→输出列 | 处理前缺失单元格 | 处理后缺失单元格 |
|---|---:|---:|---:|---:|
| dataset1 | 137,167 | 40→77 | 2,146,049 | 0 |
| dataset2 | 258,446 | 40→77 | 3,848,641 | 0 |
| dataset3 | 113,640 | 40→77 | 1,321,739 | 0 |

上述缺失数量是40个输入字段各列缺失数之和，不是缺失记录行数。原文件中的业务缺失标记仍保留，只有新输入矩阵完成填补。

新增15项本地测试，项目累计71项通过，覆盖训练/验证隔离、0与缺失区分、固定7列星期编码、整列缺失、不读取标签、输出保护和分块一致性。另独立重算训练中位数，逐项检查509,253行的填充值、31列缺失指示和7列星期编码，无缺失、无无穷值、无行数变化。三个源文件运行前后SHA256一致；保存的Pipeline不提供分类预测接口。

标准化已在下一节单独完成；分类模型尚未训练。

## 仅标准化数值输入（不训练模型）

```powershell
python -m src.standardize --chunksize 100000
```

`src/standardize.py` 读取三份 `preprocessed/dataset*_preprocessed.csv`，只用dataset1确定标准化参数，再原样应用于dataset2和dataset3。不读取标签，不训练分类器，不做调参、预测或评估。

77列分为两组，按字段含义而非验证/测试集的数值分布决定：

- 37列数值特征：距离、次数、金额、折扣、比例、时间间隔等，使用 `z = (x - 训练均值) / 训练标准差`。
- 40列二元特征：31列缺失标记、7列星期独热，以及 `is_man_jian`、`is_weekend`，保持原来的0/1不变。

使用scikit-learn `StandardScaler`，方差为总体方差（`ddof=0`）。训练中为常数的数值列使用除数1，避免除零。标准化可能产生负值或大于1的数，这是正常结果；它不是把数值压缩到0～1。训练集非常数数值列的均值约为0、标准差约为1；验证集和测试集沿用训练参数，不要求各自均值为0。

输出另存到 `data/processed/standardized/`，保持三组各自的行数、全部77列的列名、列序和样本顺序：

```text
dataset1_standardized.csv  # 训练：137,167行 × 77列
dataset2_standardized.csv  # 验证：258,446行 × 77列
dataset3_standardized.csv  # 测试：113,640行 × 77列
standardizer.joblib        # 只拟合37列均值/方差的变换器，不是分类模型
metadata.json              # 哪些列标准化、哪些列保留、拟合来源、参数及输入校验值
scaling_rules.csv          # 37列各自的训练均值、方差、标准差和实际除数
summary.csv                # 各组行数、列数、标准化/保留列数
```

标签仍保存在对应的 `features_offline/dataset1_offline.csv` 和 `dataset2_offline.csv`，与新输入矩阵逐行对应，没有被标准化。原始数据、特征文件和preprocessed输入文件均未覆盖；输出目录已存在时程序拒绝覆盖。

复用已保存变换器时，使用 `src.standardize.apply_standardizer(frame, standardizer)`，让它只变换37列并保留其余列及顺序；不要把全部77列直接传给只拟合了37列的内部StandardScaler。

新增11项本地测试，项目累计82项通过。另独立计算训练均值和总体方差，逐项核验全部509,253行的37个标准化公式、40个二元列不变、行列顺序不变及所有值有限；原preprocessed文件运行前后SHA256一致。训练标准化数值列的最大均值绝对误差约为 `7.39e-16`，最大标准差偏差约为 `2.22e-16`。

至此只完成特征准备及预处理，未创建或训练逻辑回归等分类模型。下一步训练需用户另行要求。

## Python 环境

当前项目虚拟环境：

```text
Python 3.10.7
pip 26.3
D:\O2O\.venv
```

在 PowerShell 中进入项目并激活环境：

```powershell
Set-Location D:\O2O
.\.venv\Scripts\Activate.ps1
```

依赖已安装并通过 `pip check` 验证。重新安装时执行：

```powershell
python -m pip install -r requirements.txt
```

已验证的核心版本：

```text
NumPy 2.2.6
pandas 2.3.3
scikit-learn 1.7.2
Matplotlib 3.10.9
Seaborn 0.13.2
XGBoost 3.2.0
LightGBM 4.7.0
pytest 9.2.0
```

待第一版代码稳定后，再记录经过验证的 Python 版本并冻结依赖版本，以保证实验可复现。

## 参考实现

- wepe, `O2O-Coupon-Usage-Forecast`: https://github.com/wepe/O2O-Coupon-Usage-Forecast

本项目将参考其时间滑窗和分组特征工程思路，但使用现代 Python 独立实现，并区分严格时间特征与竞赛型泄漏特征。
