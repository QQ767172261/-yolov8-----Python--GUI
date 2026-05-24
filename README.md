如何使用深度学习目标检测框架yolov8训练道路减速带数据集 识别道路中的减速带
@[toc]
道路减速带检测 3800张 减速带 标注voc yolo
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b746ea8ce29644cab33b053ef308a458.png)

格式VOC (XML)，选配Y0L0(TXT) .
label| pic_ num| box_ num
Speed Bump: (3870， 4278)
total: (3870， 4278)![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4e01ae89f2ae4c0a8fef5d259259fc37.png)

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3a50e72ec04e48c7bff2383fee350bce.png)
同学，需要准备数据集，并准备训练

### 准备工作

1. **安装依赖**：首先确保您的环境中已安装了必要的依赖项。
   ```bash
   pip install ultralytics
   ```

2. **转换数据格式（如果需要）**：如果您主要使用YOLO格式进行训练，则需确保所有图像文件夹及其对应的标签文件夹结构正确。YOLO格式的数据集通常包含一个`images`文件夹和一个`labels`文件夹，分别存放图像和对应的txt格式标签文件。如果您的数据是VOC格式，您可能需要将其转换为YOLO格式。可以使用脚本或工具来完成这一任务，但假设这里我们已经有合适的YOLO格式数据集。

### 数据集组织

确保您的数据集按以下结构组织：
```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

同时，提供一个`data.yaml`文件，内容如下：

```yaml
train: ./dataset/images/train
val: ./dataset/images/val
test: ./dataset/images/test

nc: 1 # 类别数量
names: ['Speed Bump'] # 类别名称
```

### 训练模型

以下是详细的训练代码示例：

```python
from ultralytics import YOLO
import os

def main():
    # 加载预训练的YOLOv8模型
    model = YOLO('yolov8n.pt')  # 可根据需求选择其他版本如'yolov8s.pt', 'yolov8m.pt'等
    
    # 开始训练
    results = model.train(
        data='./path/to/data.yaml',  # 替换为您的data.yaml路径
        epochs=300,  # 根据需要调整epoch数量
        imgsz=640,  # 输入图像尺寸
        batch=16,  # 批次大小，根据GPU内存调整
        project='./runs/detect',  # 训练结果保存位置
        name='speed_bump_detection',  # 实验名称
        optimizer='SGD',  # 优化器类型
        device='0',  # 使用第0号GPU，'cpu'表示使用CPU
        save=True,  # 是否保存模型权重
        cache=True,  # 是否缓存数据到内存加速训练
    )

if __name__ == '__main__':
    main()
```

### 验证模型

在训练完成后，您可以对模型进行验证以评估其性能。

```python
# 加载最佳权重
model = YOLO('./runs/detect/speed_bump_detection/weights/best.pt')

# 对验证集进行评估
results = model.val(
    data='./path/to/data.yaml',
    split='val',  # 或者'test'
)
```

### 模型推理

完成模型训练和评估后，您可以使用该模型进行推理，识别新图片中的减速带。

```python
# 使用训练好的模型进行预测
results = model.predict(
    source='./path/to/new_images/',  # 新图片的路径
    save=True,  # 是否保存结果
    project='./runs/detect/predictions',
    name='speed_bump_predictions'
)
```

为了构建一个减速带识别系统并为其配备用户界面，我们可以使用Python中的几种技术。这里我们将使用`tkinter`来创建图形用户界面（GUI），并结合YOLOv8模型进行图像或视频的减速带检测。以下是一个简化的示例，展示了如何实现这一目标。

### 1. 安装必要的库

确保安装了所有必要的依赖：

```bash
pip install ultralytics opencv-python pillow
```

### 2. 构建用户界面和减速带识别系统

下面的代码演示了如何构建一个简单的GUI，并集成YOLOv8模型用于减速带识别。

#### 关键代码

首先，导入必要的库：

```python
from tkinter import Tk, Label, Button, filedialog, Canvas, NW
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import numpy as np
```

接下来，定义加载YOLO模型的函数以及处理图片的函数：

```python
def load_model():
    """加载预训练的YOLOv8模型"""
    model = YOLO('yolov8n.pt')  # 根据实际情况替换为您训练好的模型路径
    return model

model = load_model()

def detect_speed_bump(image_path):
    """使用YOLO模型检测减速带"""
    results = model.predict(source=image_path)
    img = cv2.imread(image_path)
    for result in results:
        boxes = result.boxes.numpy()
        for box in boxes:
            r = box.xyxy
            x1, y1, x2, y2 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return img
```

然后，构建GUI界面：

```python
class App:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)

        self.canvas = Canvas(window, width=640, height=480)
        self.canvas.pack()

        self.btn_select_image = Button(window, text="选择图片", width=20, command=self.select_image)
        self.btn_select_image.pack(anchor='center', expand=True)

        self.window.mainloop()

    def select_image(self):
        path = filedialog.askopenfilename()
        if len(path) > 0:
            image = detect_speed_bump(path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
            self.image_on_canvas = ImageTk.PhotoImage(image)
            self.canvas.create_image(0, 0, anchor=NW, image=self.image_on_canvas)
```

最后，启动应用程序：

```python
root = Tk()
App(root, "减速带识别系统")
```



