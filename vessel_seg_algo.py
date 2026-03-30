import cv2
import numpy as np
import os
import glob

def get_safe_roi_mask(img, erosion_iters=7):
    """
    【新增算子】：ROI 提取与边缘伪影屏蔽
    利用形态学方法动态提取手指内部的安全区域，彻底隔离皮肤边缘产生的高梯度干扰。
    """
    # 1. 粗略高斯模糊，去除表面噪点，便于寻找手指整体轮廓
    blur = cv2.GaussianBlur(img, (15, 15), 0)
    
    # 2. Otsu 动态阈值提取手指剪影 (假设红外下手指较亮，背景较暗)
    _, silhouette = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 3. 核心：形态学腐蚀 (向内剥皮)。
    # kernel 大小和 iterations 决定了向内收缩的厚度，完美避开高梯度边缘。
    kernel = np.ones((11, 11), np.uint8)
    safe_roi_mask = cv2.erode(silhouette, kernel, iterations=erosion_iters)
    
    return safe_roi_mask

def core_vessel_segmentation(img, roi_mask):
    """
    核心特征提取算子：基于物理光学特性的降维打击
    针对红外成像中“表皮高频纹理(细纹/毛孔)掩盖皮下低频结构(静脉)”的痛点，
    摒弃常规保边算法，采用“深度低通抹平 + 自定义高通提取”的策略。
    """
    # ---------------------------------------------------------
    # 1. 初始降噪与背景光照归一化
    # ---------------------------------------------------------
    img_median = cv2.medianBlur(img, 5)
    img_gaussian = cv2.GaussianBlur(img_median, (0, 0), 15)
    
    # 利用大核膨胀“吃掉”微弱的血管特征，只保留背景光斑分布，随后反相
    # 这一步极其廉价且高效地对抗了红外镜头的中心过曝/边缘暗角问题
    img_maximum = cv2.dilate(img_gaussian, None, iterations=11)
    img_inverted = cv2.bitwise_not(img_maximum)
    
    # ---------------------------------------------------------
    # 2. 深度低通滤波与级联对比度逼近 (核心对抗层)
    # ---------------------------------------------------------
    img_gaussian2 = cv2.GaussianBlur(img_inverted, (0, 0), 15)
    img_minimum = cv2.erode(img_gaussian2, None, iterations=11)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(11, 13))
    img_clahe = clahe.apply(img_minimum)
    
    img_gaussian3 = cv2.GaussianBlur(img_clahe, (0, 0), 15)
    img_minimum2 = cv2.erode(img_gaussian3, None, iterations=11)
    img_clahe2 = clahe.apply(img_minimum2)
    
    img_gaussian4 = cv2.GaussianBlur(img_clahe2, (0, 0), 15)
    img_minimum3 = cv2.erode(img_gaussian4, None, iterations=15)

    # ---------------------------------------------------------
    # 3. 强迫高通提取
    # ---------------------------------------------------------
    kernel = np.array([[-1, -1, -1, -1, -1],
                       [-1, -1, -1, -1, -1],
                       [-1, -1, 24, -1, -1],
                       [-1, -1, -1, -1, -1],
                       [-1, -1, -1, -1, -1]], dtype=np.float32)
    img_convolved = cv2.filter2D(img_minimum3, -1, kernel)

    # ---------------------------------------------------------
    # 4. 二值化分割 & 【应用 ROI 遮罩】
    # ---------------------------------------------------------
    img_median2 = cv2.medianBlur(img_convolved, 9)
    _, img_binary = cv2.threshold(img_median2, 30, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 【关键修改】：在提取出所有特征后，利用提前算好的安全掩码，将边缘伪影一刀切掉！
    img_masked = cv2.bitwise_and(img_binary, img_binary, mask=roi_mask)
    
    raw_vessel_mask = cv2.medianBlur(img_masked, 5)
    
    return raw_vessel_mask

def remove_pores_safely(raw_mask, min_pixels_threshold=80):
    """
    拓扑结构清洗：利用连通域面积统计进行降噪。
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    clean_mask = np.zeros_like(raw_mask)
    
    for i in range(1, num_labels):
        area_pixels = stats[i, cv2.CC_STAT_AREA] 
        if area_pixels > min_pixels_threshold:
            clean_mask[labels == i] = 255
            
    return clean_mask

def create_visualization(original_img, clean_mask, roi_mask):
    """
    生成三拼对比验证图，并可视化 ROI 裁剪区域
    """
    color_bg = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
    
    # 制作红色血管图层
    red_overlay = np.zeros_like(color_bg)
    red_overlay[:] = (0, 0, 255) 
    red_vessels = cv2.bitwise_and(red_overlay, red_overlay, mask=clean_mask)
    
    # 将 ROI 外的边缘区域稍微调暗，增强视觉专业感 (展示出系统知道哪里是边缘)
    darken_mask = cv2.bitwise_not(roi_mask)
    darkened_bg = color_bg.copy()
    darkened_bg[darken_mask == 255] = darkened_bg[darken_mask == 255] // 2 
    
    background = cv2.bitwise_and(darkened_bg, darkened_bg, mask=cv2.bitwise_not(clean_mask))
    hard_overlay = cv2.add(background, red_vessels)
    
    blended_result = cv2.addWeighted(darkened_bg, 0.7, hard_overlay, 0.3, 0)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    def add_label(img, text):
        cv2.putText(img, text, (20, 40), font, 1.2, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, text, (20, 40), font, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    pane1 = add_label(color_bg.copy(), "Original (NIR)")
    pane2 = add_label(cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR), "Cleaned Network")
    pane3 = add_label(blended_result, "Overlay & ROI")
    
    return np.hstack((pane1, pane2, pane3))

def batch_process_directory(input_dir, output_dir):
    """
    批量执行流水线
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    image_paths = []
    for ext in ('*.bmp', '*.jpg', '*.jpeg', '*.png'):
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    
    if not image_paths:
        print(f"未在 {input_dir} 目录下找到受支持的图像文件。")
        return

    print(f"检测到 {len(image_paths)} 张图像，启动静脉特征提取流水线...")

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        print(f"正在处理: {filename} ...")
        
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        # Pipeline 0: 动态提取安全计算区域 (裁掉危险边缘)
        # 如果边缘去得不够干净，可以把 erosion_iters 从 7 调大到 10 或 15
        roi_mask = get_safe_roi_mask(img, erosion_iters=7)
            
        # Pipeline 1: 物理降维特征提取 (传入 ROI 掩码进行后期裁剪)
        raw_mask = core_vessel_segmentation(img, roi_mask)
        
        # Pipeline 2: 拓扑结构去噪
        clean_mask = remove_pores_safely(raw_mask, min_pixels_threshold=90)
        
        # Pipeline 3: 生成验证图例 (加入 roi_mask 用于可视化暗角效果)
        final_showcase = create_visualization(img, clean_mask, roi_mask)
        
        out_path = os.path.join(output_dir, f"showcase_{os.path.splitext(filename)[0]}.jpg")
        cv2.imwrite(out_path, final_showcase)

    print(f"流水线执行完毕！结果已保存至: {output_dir}")

if __name__ == "__main__":
    INPUT_FOLDER = "./raw2_images"   
    OUTPUT_FOLDER = "./result2_images" 
    
    batch_process_directory(INPUT_FOLDER, OUTPUT_FOLDER)