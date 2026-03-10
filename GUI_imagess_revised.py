import sys
import cv2
import numpy as np
import argparse
import random
import torch
import torch.backends.cudnn as cudnn
import datetime
from functions import *

from segmentation import *

from utils.torch_utils import select_device
from models.experimental import attempt_load
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.datasets import letterbox
from utils.plots import plot_one_box
import winsound
import matplotlib.pyplot as plt

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import (QApplication, QWidget, QPushButton, 
                             QVBoxLayout, QLabel, QLineEdit, QHBoxLayout)
from PyQt5.QtGui import QImage, QPixmap
from PIL import Image, ImageDraw, ImageFont


from template_matching import *
import pandas as pd  # 添加pandas库用于Excel导出

def add_bubble_statistics_to_image(img, stats_dict, font_size=20):
    """
    在图像右上角添加泡沫统计信息（支持中文）
    
    参数:
    - img: 通过cv2.imread读取的图像
    - stats_dict: 包含统计信息的字典
    - font_size: 字体大小
    
    返回:
    - 添加了统计信息的图像
    """
    
    # 复制图像，避免修改原图
    img_with_text = img.copy()
    
    # 将BGR图像转换为RGB（PIL使用RGB）
    img_rgb = cv2.cvtColor(img_with_text, cv2.COLOR_BGR2RGB)
    
    # 转换为PIL图像
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    
    # 加载中文字体（需要系统中文字体文件）
    # Windows系统可以使用"simsun.ttc"，Linux可以使用"NotoSansCJK-Regular.ttc"
    try:
        font = ImageFont.truetype("simsun.ttc", font_size)
    except:
        try:
            font = ImageFont.truetype("NotoSansCJK-Regular.ttc", font_size)
        except:
            # 如果找不到中文字体，使用默认字体（可能不支持中文）
            font = ImageFont.load_default()
            print("警告：未找到中文字体，可能无法正常显示中文")
    
    # 构建要显示的文本列表
    texts = [
        f"泡沫总个数: {stats_dict.get('total_count', 'N/A')}",
        f"泡沫总面积: {stats_dict.get('total_area', 'N/A')}",
        f"最大值: {stats_dict.get('max_value', 'N/A')}",
        f"最小值: {stats_dict.get('min_value', 'N/A')}",
        f"均值: {stats_dict.get('mean_value', 'N/A')}",
        f"中位数: {stats_dict.get('median_value', 'N/A')}",
        f"上四分位数: {stats_dict.get('q3_value', 'N/A')}",
        f"下四分位数: {stats_dict.get('q1_value', 'N/A')}",
        f"泡沫绝对面积: {stats_dict.get('absolute_area', 'N/A')}"
    ]
    
    # 计算文本框的尺寸
    padding = 15
    line_height = font_size + 10
    
    # 计算最大文本宽度
    max_text_width = 0
    for text in texts:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        max_text_width = max(max_text_width, text_width)
    
    box_width = max_text_width + 2 * padding
    box_height = len(texts) * line_height + 2 * padding
    
    # 获取图像尺寸
    img_height, img_width = img.shape[:2]
    
    # 计算文本框位置（右上角）
    box_x = img_width - box_width - 20  # 距离右边20像素
    box_y = 20  # 距离顶部20像素
    
    # 创建半透明背景
    overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle(
        [box_x, box_y, box_x + box_width, box_y + box_height],
        fill=(0, 0, 0, 180)  # 黑色，半透明
    )
    
    # 合并原图和半透明背景
    pil_img = Image.alpha_composite(pil_img.convert('RGBA'), overlay).convert('RGB')
    draw = ImageDraw.Draw(pil_img)
    
    # 添加文本
    text_color = (255, 255, 255)  # 白色
    for i, text in enumerate(texts):
        y_pos = box_y + padding + (i * line_height)
        draw.text((box_x + padding, y_pos), text, fill=text_color, font=font)
    
    # 转换回OpenCV格式（BGR）
    result_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    return result_img

def add_bubble_statistics_to_image_simple(img, stats_dict, font_path="simsun.ttc", font_size=20):
    """
    简化版本：在图像右上角添加泡沫统计信息（支持中文）
    使用更简单的方法创建背景
    """
    
    # 将BGR图像转换为RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    
    # 加载字体
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        print(f"无法加载字体 {font_path}，尝试使用默认字体")
        font = ImageFont.load_default()
    
    # 构建文本
    texts = [
        f"泡沫总个数: {stats_dict.get('total_count', 'N/A')}",
        f"泡沫总面积: {stats_dict.get('total_area', 'N/A')}",
        f"最大值: {stats_dict.get('max_value', 'N/A')}",
        f"最小值: {stats_dict.get('min_value', 'N/A')}",
        f"均值: {stats_dict.get('mean_value', 'N/A')}",
        f"中位数: {stats_dict.get('median_value', 'N/A')}",
        f"上四分位数: {stats_dict.get('q3_value', 'N/A')}",
        f"下四分位数: {stats_dict.get('q1_value', 'N/A')}",
        f"泡沫绝对面积: {stats_dict.get('absolute_area', 'N/A')}"
    ]
    
    padding = 15
    line_height = font_size + 8
    
    # 直接在图像上绘制背景和文字
    img_height, img_width = img.shape[:2]
    
    # 计算文本框尺寸
    max_width = 0
    for text in texts:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        max_width = max(max_width, text_width)
    
    box_width = max_width + 2 * padding
    box_height = len(texts) * line_height + 2 * padding
    box_x = img_width - box_width - 20
    box_y = 20
    
    # 绘制半透明背景
    for y in range(box_y, box_y + box_height):
        for x in range(box_x, box_x + box_width):
            r, g, b = pil_img.getpixel((x, y))
            # 添加黑色半透明覆盖
            pil_img.putpixel((x, y), (r//2, g//2, b//2))
    
    # 重新创建draw对象
    draw = ImageDraw.Draw(pil_img)
    
    # 添加文本
    for i, text in enumerate(texts):
        y_pos = box_y + padding + (i * line_height)
        draw.text((box_x + padding, y_pos), text, fill=(255, 255, 255), font=font)
    
    # 转换回OpenCV格式
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# 计算统计信息的函数（保持不变）
def calculate_bubble_statistics(bubble_areas, bowl_area):
    """
    计算泡沫面积的统计信息
    """
    if not bubble_areas:
        return {}
    

    ## 7.2cm 
    area = np.pi * (7.2/2)**2
    bubble_areas = np.array(bubble_areas)
    
    stats = {
        'total_count': len(bubble_areas),
        'total_area': np.sum(bubble_areas),
        'max_value': np.max(bubble_areas),
        'min_value': np.min(bubble_areas),
        'mean_value': np.mean(bubble_areas),
        'median_value': np.median(bubble_areas),
        'q1_value': np.percentile(bubble_areas, 25),
        'q3_value': np.percentile(bubble_areas, 75),
        'absolute_area': 2*np.sum(bubble_areas)  * (area / bowl_area)
    }
    
    # 格式化数值
    for key in stats:
        if isinstance(stats[key], (int, float)):
            stats[key] = round(stats[key], 4) 
    
    return stats

class ImageLoaderApp(QWidget):
    def __init__(self):
        super().__init__()

        self.initUI()

        ### 
        img_size = 640
        parser = argparse.ArgumentParser()
        ###### 模型训练权重
        parser.add_argument('--weights', nargs='+', type=str,
                            default='./model/best.pt', help='model.pt path(s)')
        # file/folder, 0 for webcam
        parser.add_argument('--source', type=str,
                            default='data/images', help='source')
        parser.add_argument('--img-size', type=int,
                            default=img_size, help='inference size (pixels)')
        parser.add_argument('--conf-thres', type=float,
                            default=0.25, help='object confidence threshold')
        parser.add_argument('--iou-thres', type=float,
                            default=0.45, help='IOU threshold for NMS')
        #### device cpu
        parser.add_argument('--device', default='cpu',
                            help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
        parser.add_argument(
            '--view-img', action='store_true', help='display results')
        parser.add_argument('--save-txt', action='store_true',
                            help='save results to *.txt')
        parser.add_argument('--save-conf', action='store_true',
                            help='save confidences in --save-txt labels')
        parser.add_argument('--nosave', action='store_true',
                            help='do not save images/videos')
        parser.add_argument('--classes', nargs='+', type=int,
                            help='filter by class: --class 0, or --class 0 2 3')
        parser.add_argument(
            '--agnostic-nms', action='store_true', help='class-agnostic NMS')
        parser.add_argument('--augment', action='store_true',
                            help='augmented inference')
        parser.add_argument('--update', action='store_true',
                            help='update all models')
        parser.add_argument('--project', default='runs/detect',
                            help='save results to project/name')
        parser.add_argument('--name', default='exp',
                            help='save results to project/name')
        parser.add_argument('--exist-ok', action='store_true',
                            help='existing project/name ok, do not increment')
        self.opt = parser.parse_args()
       
        source, weights, view_img, save_txt, imgsz = self.opt.source, self.opt.weights, self.opt.view_img, self.opt.save_txt, self.opt.img_size

        self.device = select_device(self.opt.device)
        #print('device:', self.device)
        self.half = self.device.type != 'cpu'  # half precision only supported on CUDA
        #print('half:', self.half)

        cudnn.benchmark = True

        # Load model
        self.model = attempt_load(
            weights, map_location=self.device)  # load FP32 model
        #print('model:', self.model)

        stride = int(self.model.stride.max())  # model stride
        #print('stride:', stride)
        self.imgsz = check_img_size(imgsz, s=stride)  # check img_size
        #print('self.imgsz:', self.imgsz)

        if self.half:
            self.model.half()  # to FP16

        # Get names and colors
        self.names = self.model.module.names if hasattr(
            self.model, 'module') else self.model.names

        self.colors = [[random.randint(0, 255)
                        for _ in range(3)] for _ in self.names]

    def initUI(self):
        self.setWindowTitle('YOLOv7气泡检测')

        # 主布局
        mainLayout = QVBoxLayout()

        # 按钮布局
        buttonLayout = QHBoxLayout()
        
        # 图像载入按钮
        self.loadButton = QPushButton('图片检测', self)
        self.loadButton.clicked.connect(self.loadImage)
        buttonLayout.addWidget(self.loadButton)
        
        # 多文件预测按钮
        self.multiFileButton = QPushButton('多文件预测', self)
        self.multiFileButton.clicked.connect(self.multiFilePrediction)
        buttonLayout.addWidget(self.multiFileButton)
        
        mainLayout.addLayout(buttonLayout)

        # 文本输出框
        self.outputBox = QLineEdit(self)
        mainLayout.addWidget(self.outputBox)

        # 图片显示布局
        imageLayout = QHBoxLayout()
        
        # 左侧图片显示组件
        self.imageLabel1 = QLabel(self)
        self.imageLabel1.setFixedSize(800, 800)  # 设置固定大小
        imageLayout.addWidget(self.imageLabel1)

        # 右侧图片显示组件
        self.imageLabel2 = QLabel(self)
        self.imageLabel2.setFixedSize(800, 800)  # 设置固定大小
        imageLayout.addWidget(self.imageLabel2)

        # 将图片显示布局添加到主布局
        mainLayout.addLayout(imageLayout)

        self.setLayout(mainLayout)

    def loadImage(self):
        #     # 输出框显示图像的平均颜色值
        #     avgColor = np.mean(image, axis=(0, 1))
        #     self.outputBox.setText(f'平均颜色: {avgColor}')
        name_list = []

        img_name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "打开图片", "", "All Files(*);;*.jpg;;*.png")
        if not img_name:
            return
        save_name = img_name.split('/')[-1][0:-5] + '_detection.png'
        
        img = cv2.imread(img_name)


        template_path = "template.jpg"  # 替换为您的模板路径
    
        
        # 读取原始图像和模板
        original_img = img
        template_img = cv2.imread(template_path)
            
            # 执行模板匹配分割
        result_img, segmented_regions, match_result = template_matching_segmentation(
                original_img, template_img, threshold=0.6
            )
        # plt.imshow(result_img)  
        # plt.show()
        result_img = segmented_regions[0]
        seg_h, seg_w, seg_ch = result_img.shape
        print(seg_h, seg_w, seg_ch)
        
        original_img = img.copy()
        h, w, ch = img.shape

        print(h, w, ch)
        showimg = img
        with torch.no_grad():
            img = letterbox(img, new_shape=self.opt.img_size)[0]
            # Convert
            # BGR to RGB, to 3x416x416
            img = img[:, :, ::-1].transpose(2, 0, 1)
            img = np.ascontiguousarray(img)
            img = torch.from_numpy(img).to(self.device)
            img = img.half() if self.half else img.float()  # uint8 to fp16/32
            img /= 255.0  # 0 - 255 to 0.0 - 1.0
            if img.ndimension() == 3:
                img = img.unsqueeze(0)
            # Inference
            pred = self.model(img, augment=self.opt.augment)[0]
            
            # Apply NMS
            pred = non_max_suppression(pred, self.opt.conf_thres, self.opt.iou_thres, classes=self.opt.classes,
                                       agnostic=self.opt.agnostic_nms)
            
            # Process detections
            #####################  处理预测的结果
            i_count = 0
            area_sum = 0 
            area_all_list = []
            bowl_area = seg_h*seg_w*(np.pi/4)

            for i, det in enumerate(pred):
                
                if det is not None and len(det):
                    # Rescale boxes from img_size to im0 size
                    det[:, :4] = scale_coords(
                        img.shape[2:], det[:, :4], showimg.shape).round()

                    for *xyxy, conf, cls in reversed(det):
                        i_count += 1
                        x1 = int(xyxy[0])
                        y1 = int(xyxy[1])
                        x2 = int(xyxy[2])
                        y2 = int(xyxy[3])

                        # area_all = ((y1-y2)*(x1-x2)*(np.pi/4)) # / bowl_area
                        height = (y2-y1) / 2
                        weight = (x2-x1) / 2
                        area_all = np.pi * height * weight # / bowl_area
                        area_all_list.append(area_all)
                        area_sum += area_all

                        label = '%s %.2f, NO %d' % (self.names[int(cls)], conf, i_count)
                        name_list.append(self.names[int(cls)])
                        plot_one_box(xyxy, showimg, label=label,
                                     color=self.colors[int(cls)], line_thickness=2)
        
        
        bubble_stats = calculate_bubble_statistics(area_all_list, bowl_area)
        # 在图像上添加统计信息（使用支持中文的版本）
        showimg = add_bubble_statistics_to_image_simple(showimg, bubble_stats, font_size=100)
        cv2.imwrite('{}'.format(save_name), showimg)

        self.result = cv2.cvtColor(showimg, cv2.COLOR_BGR2BGRA)
        self.result = cv2.resize(
            self.result, (h, w), interpolation=cv2.INTER_AREA)
        self.QtImg = QtGui.QImage(
            self.result.data, self.result.shape[1], self.result.shape[0], QtGui.QImage.Format_RGB32)
        self.imageLabel2.setPixmap(QtGui.QPixmap.fromImage(self.QtImg))
        #self.imageLabel2.setFixedSize(h, w)  # 设置固定大小
        self.imageLabel2.setScaledContents(True)  # 自动调整内容
        
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        # 转为QImage格式
        h, w, ch = original_img.shape
        bytesPerLine = ch * w
        qImg = QImage( original_img.data, w, h, bytesPerLine, QImage.Format_RGB888)
        self.imageLabel1.setPixmap(QPixmap.fromImage(qImg))
        #self.imageLabel1.setFixedSize(h, w)  # 设置固定大小
        self.imageLabel1.setScaledContents(True)  # 自动调整内容

        self.outputBox.setText(f'气泡个数: {i_count},相对面积: {100*2*area_sum/bowl_area}%')

    def multiFilePrediction(self):
        """
        多文件预测函数
        批量处理多个图片文件，并将结果保存到Excel
        """
        # 选择多个图片文件
        file_names, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "选择多个图片文件", "", "All Files(*);;*.jpg;;*.png;;*.jpeg")
        
        if not file_names:
            return
        
        # 设置模板路径
        template_path = "template.jpg"
        template_img = cv2.imread(template_path)
        
        # 创建结果列表
        results = []
        
        # 处理每个文件
        for img_name in file_names:
            print(f"处理文件: {img_name}")
            
            # 读取图像
            img = cv2.imread(img_name)
            if img is None:
                print(f"无法读取图像: {img_name}")
                continue
            
            # 执行模板匹配分割
            result_img, segmented_regions, match_result = template_matching_segmentation(
                img, template_img, threshold=0.6
            )
            
            if segmented_regions:
                result_img = segmented_regions[0]
                seg_h, seg_w, seg_ch = result_img.shape
                bowl_area = seg_h * seg_w * (np.pi / 4)
            else:
                print(f"模板匹配失败: {img_name}")
                continue
            
            # 准备检测
            showimg = img.copy()
            with torch.no_grad():
                # 预处理图像
                img_processed = letterbox(img, new_shape=self.opt.img_size)[0]
                img_processed = img_processed[:, :, ::-1].transpose(2, 0, 1)
                img_processed = np.ascontiguousarray(img_processed)
                img_processed = torch.from_numpy(img_processed).to(self.device)
                img_processed = img_processed.half() if self.half else img_processed.float()
                img_processed /= 255.0
                if img_processed.ndimension() == 3:
                    img_processed = img_processed.unsqueeze(0)
                
                # 推理
                pred = self.model(img_processed, augment=self.opt.augment)[0]
                
                # NMS
                pred = non_max_suppression(pred, self.opt.conf_thres, self.opt.iou_thres, 
                                          classes=self.opt.classes, agnostic=self.opt.agnostic_nms)
                
                # 处理检测结果
                i_count = 0
                area_sum = 0
                area_all_list = []
                
                for i, det in enumerate(pred):
                    if det is not None and len(det):
                        # 缩放边界框
                        det[:, :4] = scale_coords(
                            img_processed.shape[2:], det[:, :4], showimg.shape).round()
                        
                        for *xyxy, conf, cls in reversed(det):
                            i_count += 1
                            x1 = int(xyxy[0])
                            y1 = int(xyxy[1])
                            x2 = int(xyxy[2])
                            y2 = int(xyxy[3])
                            
                            height = (y2 - y1) / 2
                            weight = (x2 - x1) / 2
                            area_all = np.pi * height * weight
                            area_all_list.append(area_all)
                            area_sum += area_all
            
            # 计算统计信息
            bubble_stats = calculate_bubble_statistics(area_all_list, bowl_area)
            
            # 计算相对面积
            relative_area = 100 * 2 * area_sum / bowl_area if bowl_area > 0 else 0
            
            # 收集结果
            file_result = {
                '文件名': img_name.split('/')[-1],  # 只取文件名，不含路径
                '泡沫总个数': bubble_stats.get('total_count', 0),
                '泡沫总面积': bubble_stats.get('total_area', 0),
                '最大值': bubble_stats.get('max_value', 0),
                '最小值': bubble_stats.get('min_value', 0),
                '均值': bubble_stats.get('mean_value', 0),
                '中位数': bubble_stats.get('median_value', 0),
                '上四分位数': bubble_stats.get('q3_value', 0),
                '下四分位数': bubble_stats.get('q1_value', 0),
                '泡沫绝对面积': bubble_stats.get('absolute_area', 0),
                '相对面积(%)': round(relative_area, 4)
            }
            
            results.append(file_result)
            
            # 更新输出框显示当前处理进度
            self.outputBox.setText(f'已处理: {len(results)}/{len(file_names)} 个文件')
            QApplication.processEvents()  # 更新GUI
        
        # 将结果保存到Excel
        if results:
            df = pd.DataFrame(results)
            
            # 选择保存路径
            save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "保存结果", "bubble_statistics.xlsx", "Excel Files (*.xlsx)")
            
            if save_path:
                try:
                    df.to_excel(save_path, index=False)
                    self.outputBox.setText(f"结果已保存到: {save_path}")
                    print(f"结果已保存到: {save_path}")
                    
                    # 显示前几行数据预览
                    print("\n数据预览:")
                    print(df.head())
                    
                except Exception as e:
                    self.outputBox.setText(f"保存失败: {str(e)}")
                    print(f"保存失败: {str(e)}")
            else:
                self.outputBox.setText("未选择保存路径，结果未保存")
        else:
            self.outputBox.setText("没有可保存的结果")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = ImageLoaderApp()
    ex.resize(1000, 800)
    ex.show()
    sys.exit(app.exec_())