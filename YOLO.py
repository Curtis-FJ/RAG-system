from ultralytics import YOLO
import os


class YOLODetector:
    def __init__(self, model_path, class_path):
        """
        初始化 YOLO 检测器
        
        Args:
            model_path (str): YOLO 模型权重文件路径
        """
        self.model = YOLO(model_path)
        self.class_mapping = self._load_class_mapping(class_path)
    
    def _load_class_mapping(self, class_path):
        """
        加载中英类别对照表
        
        Returns:
            dict: 英文到中文的映射字典
        """
        mapping = {}
        
        with open(class_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and '(' in line:
                    en_part = line.split('(')[0].strip()
                    cn_part = line.split('(')[1].replace(')', '').strip()
                    mapping[en_part] = f"{cn_part}({en_part})"
        
        return mapping
    
    def detect_image(self, image_path, show, verbose):
        """
        对图像执行目标检测
        
        Args:
            image_path (str): 要检测的图像路径
            show (bool): 是否显示检测结果图像
            verbose (bool): 是否输出详细信息
            
        Returns:
            dict: 包含检测结果的字典
        """
        # 执行目标检测
        results = self.model(image_path)
        
        # 获取第一个结果（单张图像检测）
        result = results[0]
        
        # 提取检测框信息
        detection_info = self._extract_detection_info(result)
        
        # 固定输出检测框信息
        if verbose:
            self._print_detection_info(detection_info)
        
        # 根据show选项决定是否显示结果
        if show:
            result.show()
        
        return {
            'detection_info': detection_info,
            'result_object': result,
            'image_path': image_path
        }
    
    def _extract_detection_info(self, result):
        """
        从检测结果中提取检测框信息
        
        Args:
            result: YOLO检测结果对象
            
        Returns:
            list: 检测框信息列表
        """
        detection_info = []
        
        if result.boxes is not None:
            boxes = result.boxes
            for i, box in enumerate(boxes):
                # 获取检测框坐标
                xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                conf = box.conf[0].item()     # 置信度
                cls = box.cls[0].item()       # 类别 ID
                cls_name = self.model.names[int(cls)]  # 类别名称
                
                # 转换为中文格式（如：汽车 (car)）
                display_cls_name = self.class_mapping.get(cls_name, cls_name)
                
                detection_info.append({
                    'id': i,
                    'class_id': int(cls),
                    'class_name': display_cls_name,
                    'confidence': round(conf, 4),
                    'bbox': {
                        'x1': round(xyxy[0], 2),
                        'y1': round(xyxy[1], 2),
                        'x2': round(xyxy[2], 2),
                        'y2': round(xyxy[3], 2),
                        'width': round(xyxy[2] - xyxy[0], 2),
                        'height': round(xyxy[3] - xyxy[1], 2)
                    }
                })
        
        return detection_info
    
    def _print_detection_info(self, detection_info):
        """
        打印检测框信息
        
        Args:
            detection_info (list): 检测框信息列表
        """
        if not detection_info:
            print("未检测到任何目标")
            return
        
        print(f"检测到 {len(detection_info)} 个目标：")
        print("-" * 40)
        
        for detection in detection_info:
            bbox = detection['bbox']
            print(f"目标 {detection['id'] + 1}：")
            print(f"  类别：{detection['class_name']} (ID: {detection['class_id']})")
            print(f"  置信度：{detection['confidence']:.4f}")
            print(f"  边界框：[{bbox['x1']}, {bbox['y1']}, {bbox['x2']}, {bbox['y2']}]")
            print(f"  尺寸：{bbox['width']} × {bbox['height']} 像素")
            print("-" * 40)
    
    def export_model(self, export_format):
        """
        将模型导出为指定格式
        
        Args:
            export_format (str): 导出格式，如 "onnx"
            
        Returns:
            str: 导出模型的路径
        """
        return self.model.export(format=export_format)