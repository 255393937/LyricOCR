# 文档扫描 OCR（Document Scanner）

一个练手项目：把手机拍的文档照片，通过 OpenCV 做**自动找纸张 → 透视矫正 → 增强二值化**，输出一张端正、白底黑字的扫描件，再交给 Tesseract 做中文 OCR。

整个项目拆成两段，方便分别调试：

| 阶段 | 脚本 | 输入 | 输出 |
| --- | --- | --- | --- |
| 几何矫正 + 图像增强 | `scan.py` | `images/words.png` | `images/scanned.png` |
| 文字识别 | `test.py` | `images/scanned.png` | 终端打印识别文本 |

---

## 一、目录结构

```text
E:\CV_learning\2、OCR_profile\
├── scan.py            # 扫描件生成：边缘检测 → 找纸张 → 透视变换 → 二值化
├── test.py            # OCR：调 Tesseract 识别 scanned.png
├── README.md          # 本文档
└── images\
    ├── words.png      # 输入：待扫描的文档图片（840 × 989）
    └── scanned.png    # 输出：矫正后的白底黑字扫描件
```

---

## 二、环境准备

### 1. Python 依赖

```powershell
pip install opencv-python numpy pillow pytesseract
```

### 2. 安装 Tesseract 本体与中文语言包

`pytesseract` 只是 Python 封装，真正的识别引擎要单独装：

1. 安装 Windows 版 Tesseract（UB Mannheim 构建），安装时在 **Additional language data** 里勾选 `Chinese (Simplified)`；
2. 确认安装路径，脚本里写死的是：

```python
pytesseract.pytesseract.tesseract_cmd = r'E:\tesseract\tesseract.exe'
```

3. 验证中文包是否可用：

```powershell
& 'E:\tesseract\tesseract.exe' --list-langs
# 输出里应能看到 chi_sim 和 eng
```

> 如果没有 `chi_sim`，`lang="chi_sim+eng"` 会直接报错，识别不出中文。

---

## 三、整体流程

```mermaid
flowchart TD
    A[读取原图 words.png] --> B[记录缩放比 ratio]
    B --> C[缩放到固定尺寸]
    C --> D[灰度化 → 高斯模糊 5×5 → Canny 75/200]
    D --> E[findContours RETR_LIST 取面积前 5]
    E --> F[approxPolyDP 0.01×周长 逼近]
    F --> G{顶点数 == 4 ?}
    G -- 是 --> H[得到纸张四角 screenCnt]
    G -- 否 --> E
    H --> I[四角坐标 × ratio 还原到原图]
    I --> J[order_points 排序 tl/tr/br/bl]
    J --> K[计算输出宽高 → getPerspectiveTransform + warpPerspective]
    K --> L[灰度 → CLAHE 均衡 → 自适应阈值 15/4]
    L --> M[保存 images/scanned.png]
    M --> N[test.py: 灰度 → 3×3 模糊]
    N --> O[pytesseract: chi_sim+eng, psm 6]
    O --> P[终端打印识别文本]
```

---

## 四、逐步实现

### 第 1 步：缩放图片并记住比例

透视矫正要在**原图**上做，但找轮廓在**小图**上更快、更稳，所以先缩小再放大回去，必须记录缩放比：

```python
ratio = image.shape[0] / 500.0
original = image.copy()
image = resize_image(image, height=500)
```

小图尺寸固定后，Canny 的阈值、轮廓面积排序的阈值才有可比性；否则同一套参数在不同分辨率下效果差异很大。

### 第 2 步：边缘检测，把纸张边界找出来

```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)   # 先平滑，压掉纸张纹理和噪点
edged = cv2.Canny(gray, 75, 200)          # 双阈值提取边缘
```

这里的关键顺序是**先模糊再 Canny**。纸张边缘对比度强，模糊几乎不影响它，但能把文字笔画、纸张纹理这些“细碎边缘”抹掉，轮廓才干净。Canny 的 75/200 是经验值：75 以下的梯度视为噪声，200 以上直接确认是边缘，中间地带看连通性。

### 第 3 步：找到纸张的四个角

```python
cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

for c in cnts:
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.01 * peri, True)
    if len(approx) == 4:
        screenCnt = approx
        break
```

思路是“先粗后精”：

- `RETR_LIST` 抓出所有轮廓（不只最外层），因为纸张可能贴着图像边界，用 `RETR_EXTERNAL` 反而漏掉；
- 按面积从大到小取前 5 个 —— 纸张一定是画面里最大的物体之一，文字笔画面积小，自然被排除；
- `approxPolyDP` 做多边形逼近，容差取周长的 1%，把不规则的边缘折线压成 4 个角点。阈值太大了会把角切掉，太小了会保留一堆碎点。

### 第 4 步：四点排序 —— 把“随手给的四个点”变成 tl/tr/br/bl

`findContours` 给出的四个点顺序是不确定的，必须先确定谁是谁：

```python
s = pts.sum(axis=1)          # x + y
rect[0] = pts[np.argmin(s)]  # 左上：和最小
rect[2] = pts[np.argmax(s)]  # 右下：和最大

diff = np.diff(pts, axis=1)  # y - x
rect[1] = pts[np.argmin(diff)]  # 右上：差最小
rect[3] = pts[np.argmax(diff)]  # 左下：差最大
```

用坐标和、坐标差来定位，是这套方法里最巧妙的一处：在图形象限坐标下，左上点 `x+y` 最小，右下点 `x+y` 最大；右上点 `y-x` 最小，左下点 `y-x` 最大。只做两次 argmin/argmax，就能在任意旋转、任意顺序下稳定还原四个角。

### 第 5 步：透视变换 —— 把斜拍变成正拍

第一步先算目标图的尺寸。做法是**量四条边、取对边的最大值**：

```python
maxWidth  = max( |br - bl|, |tr - tl| )
maxHeight = max( |tr - br|, |tl - bl| )
```

取 max 而不是平均，是为了保证信息不丢失：宁可多几个像素的留白，也不要把窄边压丢内容。

然后把四个角映射到目标矩形的四个角，求 3×3 透视矩阵并重采样：

```python
dst = np.array([[0, 0], [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
M = cv2.getPerspectiveTransform(rect, dst)
warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight), flags=cv2.INTER_CUBIC)
```

`getPerspectiveTransform` 由 4 组对应点解出单应矩阵（8 个未知数、8 个方程）；`warpPerspective` 用这个矩阵反向映射每个输出像素，插值方式选 `INTER_CUBIC`，比默认的双线性更锐利，适合后续 OCR。

注意这里坐标要乘回缩放比：`screenCnt.reshape(4, 2) * ratio`，因为 `screenCnt` 是在 500 宽的小图上找到的。

### 第 6 步：增强 + 二值化，做成“白底黑字”

```python
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced = clahe.apply(warped)        # 局部对比度均衡，压掉光照不均

ref = cv2.adaptiveThreshold(enhanced, 255,
                            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                            cv2.THRESH_BINARY,
                            blockSize=15, C=4)
```

这一步是本项目相比“直接全局阈值”明显更好的地方：

- **CLAHE** 按 8×8 的小块分别做直方图均衡，拍歪的纸张常有一侧偏暗，全局阈值会把暗侧整块吃掉，而 CLAHE 能把它拉回来；
- **自适应阈值** 以每个像素 15×15 邻域的高斯加权均值作基准，减去常数 `C=4`，所以纸张上明暗渐变时也能得到干净的黑字；
- `THRESH_BINARY` 直接输出**白底黑字**，正好是 Tesseract 偏好的输入（它内部会做反色判断，但白底黑字误判更少）。

最后保存：

```python
cv2.imwrite("images/scanned.png", ref)
```

### 第 7 步：OCR 识别

`test.py` 拿到已经干净的扫描件后，只做很轻的预处理：

```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (3, 3), 0)      # 3×3，只为去掉压缩噪点

text = pytesseract.image_to_string(
    Image.open(filename),
    lang="chi_sim+eng",
    config="--psm 6 --oem 3"
)
```

两个参数的选择理由：

- `lang="chi_sim+eng"`：中英混排（歌词里有英文单词、标点），同时加载两种模型；
- `--psm 6`：**假定整张图是一块统一排版的文本**，最适合整页文档/歌词这种连续段落，比默认的 `PSM 3`（自动分页分析）更不容易把行拆碎；
- `--oem 3`：使用默认的 LSTM 引擎，对新版训练数据支持最好。

另外注意：`test.py` 先把灰度图写成一个以进程号命名的临时文件再 `Image.open`，识别完立刻 `os.remove` 清理。这样做是为了让 Tesseract 直接读磁盘文件，避免传内存对象时的编码路径问题。

---

## 五、运行方式

```powershell
cd 'E:\CV_learning\2、OCR_profile'

# 第 1 步：生成扫描件（会弹 4 次窗口，每次按任意键继续）
python scan.py -i images/words.png

# 第 2 步：识别扫描件（识别完按任意键关闭窗口）
python test.py
```

`scan.py` 参数：

| 参数 | 含义 | 示例 |
| --- | --- | --- |
| `-i` / `--image` | 待扫描的文档图片 | `images/words.png` |

---

## 六、效果对比

输入（原图，浅绿底 + 黑框排版）：

![输入图片](images/words.png)

输出（透视矫正 + 二值化后的扫描件）：

![扫描结果](images/scanned.png)

识别结果示例（节选）：

```text
=====识别结果=====
窗外的麻雀 在电线杆上多嘴
你说这一句 很有夏天的感觉
手中的铅笔 在纸上来来回回
...
```

---

## 七、参数速查

| 位置 | 参数 | 当前值 | 说明 |
| --- | --- | --- | --- |
| `ratio` | 缩放基准 | `500.0` | 与 `resize_image` 的实际尺寸口径必须一致（见已知问题 1） |
| `GaussianBlur` | 核大小 | `(5, 5)` | 噪声多可加到 7×7，边缘变糊就降回 3×3 |
| `Canny` | 双阈值 | `75, 200` | 边缘断断续续 → 降低低阈值；背景太乱 → 提高 |
| 轮廓排序 | 取前 N 个 | `5` | 纸张不是最大物体时可加大 |
| `approxPolyDP` | 近似容差 | `0.01 × peri` | 找不到 4 个角 → 调大；角点歪 → 调小 |
| `createCLAHE` | 对比度上限 / 网格 | `2.0` / `(8,8)` | 局部过曝可降 clipLimit |
| `adaptiveThreshold` | 块大小 / 常数 | `15` / `4` | 字迹太细 → 减小 blockSize 或降低 C |
| `pytesseract` | 语言 | `chi_sim+eng` | 需装中文语言包 |
| `pytesseract` | 版面模式 | `--psm 6` | 整块文本；单行文字可改 `--psm 7` |

---

## 八、已知问题与改进方向

下面几条是对照当前代码实际核实过的，不是猜测。

### 1. `resize_image` 的 `height` 参数实际失效，且 `ratio` 口径不一致

`resize_image` 的签名是 `(image, height=500, width=500, ...)`，`width` **有默认值 500**，而判断分支是：

```python
if width is None:            # 按高度缩放
    ...
else:                        # 按宽度缩放
    ratio = width / float(w)
    ...
```

调用时写的是 `resize_image(image, height=500)`，只传了 `height`，`width` 仍是默认的 500，所以**走的是 else 分支、按宽度缩放到 500**，`height=500` 被忽略。

这带来两个后果：

- 图片不是缩放到 500 高，而是 500 宽。示例图 840×989 实际变成 500×588；
- 脚本里 `ratio = image.shape[0] / 500.0`（用高度算），与实际的缩放比 `500/840` 不一致。按 840×989 计算，`ratio = 1.978`，而正确值应是 `1.68`，四角坐标被放大约 18%。`scanned.png` 输出为 502×1129，正是这个放大比例的体现。

因为示例图四周留白较多，错位后仍然框住了正文，所以“看起来能用”；换成纸张贴边、倾斜拍摄的真实照片，就会裁掉内容或框进桌面背景。

另外 `resized = cv2.resize(...)` 的缩进在 `else` 分支内，一旦以 `width=None` 调用，`if` 分支里根本没有定义 `resized`，会抛 `UnboundLocalError`。

**建议改法**（二选一，保持口径统一）：

```python
# 方案 A：明确按高度缩放，ratio 也按高度算
image = resize_image(image, height=500, width=None)
ratio = original.shape[0] / float(image.shape[0])   # 用实际缩放后的尺寸反算

# 方案 B：继续按宽度缩放，ratio 改用宽度
ratio = original.shape[1] / float(image.shape[1])
```

用“原图尺寸 ÷ 缩放后尺寸”反算最稳，不管函数内部怎么实现都不会错。

### 2. 找不到四边形时 `screenCnt` 未定义

`for c in cnts:` 循环里如果前 5 个轮廓没有一个逼近成 4 个顶点，`screenCnt` 从未赋值，STEP 2 的 `cv2.drawContours(image, [screenCnt], ...)` 会直接 `NameError`。

建议加兜底：循环前 `screenCnt = None`，循环后判断为 `None` 就提示“未检测到纸张轮廓，请换一张背景对比更明显的图”并退出。

### 3. 只取面积前 5 个轮廓

如果画面里有比纸张更大的物体（比如桌面、书本堆），纸张可能被挤到第 6 名之外。可改成“遍历全部轮廓，找第一个面积大于图像面积 20% 且能逼近为 4 点的结果”。

### 4. 窗口阻塞

`scan.py` 里有 4 处 `cv2.waitKey(0)`，必须逐次按键；`test.py` 末尾也有 `waitKey(0)`。批量处理多张图时会把流程卡住，建议加一个 `--debug` 开关，默认不弹窗。

### 5. `test.py` 依赖 `scan.py` 的产物

`test.py` 直接读 `images/scanned.png`，没有先检查文件是否存在（虽然 `cv2.imread` 返回 `None` 时会提示）。两个脚本串起来跑时，建议把 `scanned.png` 的路径也做成参数，避免顺序依赖。

---

## 九、小结

这套流程的骨架是 OCR 文档扫描的标准做法，五步各解决一个问题：

1. **边缘检测** —— 从彩色照片里把“纸”和“背景”分开；
2. **轮廓逼近** —— 从一堆碎边里挑出纸张的四个角；
3. **透视变换** —— 把斜视的四边形拉成正视的矩形；
4. **CLAHE + 自适应阈值** —— 消除光照不均，统一成白底黑字；
5. **Tesseract** —— 用 `chi_sim+eng` 和 `psm 6` 识别整块中文文本。

真正决定成败的是第 3 步和第 4 步：几何矫正决定“字有没有被拉正”，二值化决定“字边缘干不干净”。Tesseract 本身对这两件事相当敏感，前端把图处理好了，识别质量会差一个档次。

> AI生成
