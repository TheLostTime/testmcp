#!/usr/bin/env python3
"""
图片水印去除工具
使用 OpenCV 的 inpainting 算法智能去除水印
"""

import cv2
import numpy as np
import sys
from pathlib import Path


class WatermarkRemover:
    def __init__(self, image_path):
        self.image_path = image_path
        self.image = self._imread(str(image_path))
        if self.image is None:
            raise ValueError(f"无法读取图片: {image_path}")

        self.mask = None
        self.drawing = False
        self.ix, self.iy = -1, -1
        self.brush_size = 15

    @staticmethod
    def _imread(file_path):
        try:
            data = np.fromfile(file_path, dtype=np.uint8)
            if data.size == 0:
                return None
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            return img
        except Exception:
            return None

    @staticmethod
    def _imwrite(file_path, img):
        try:
            ext = Path(file_path).suffix
            if not ext:
                ext = '.png'
            success, data = cv2.imencode(ext, img)
            if success:
                data.tofile(file_path)
                return True
            return False
        except Exception:
            return False

    def select_region(self):
        print("=" * 50)
        print("水印去除工具")
        print("=" * 50)
        print("操作说明:")
        print("  - 鼠标左键拖动: 绘制水印区域")
        print("  - 鼠标右键: 调整画笔大小")
        print("  - 按 'r' 键: 重置选择")
        print("  - 按 'q' 键: 完成选择并去除水印")
        print("  - 按 'ESC' 键: 退出程序")
        print("=" * 50)

        window_name = "Watermark Remover - Press 'q' to finish"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self.mouse_callback)

        self.mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
        self.mouse_x, self.mouse_y = -1, -1

        while True:
            display = self.image.copy()

            mask_binary = (self.mask > 0).astype(np.uint8)
            if mask_binary.sum() > 0:
                overlay = display.copy()
                overlay[mask_binary > 0] = [0, 0, 255]
                cv2.addWeighted(overlay, 0.4, display, 0.6, 0, display)

                contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(display, contours, -1, (0, 255, 255), 2)

            cv2.putText(display, f"Brush size: {self.brush_size}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if self.mouse_x >= 0 and self.mouse_y >= 0:
                cv2.circle(display, (self.mouse_x, self.mouse_y), self.brush_size, (0, 255, 0), 2)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('r'):
                self.mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
            elif key == 27:
                cv2.destroyAllWindows()
                sys.exit(0)

        cv2.destroyAllWindows()
        return self.mask.sum() > 0

    def mouse_callback(self, event, x, y, flags, param):
        self.mouse_x, self.mouse_y = x, y

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.ix, self.iy = x, y
            cv2.circle(self.mask, (x, y), self.brush_size, 255, -1)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                cv2.circle(self.mask, (x, y), self.brush_size, 255, -1)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False

        elif event == cv2.EVENT_RBUTTONDOWN:
            self.brush_size = max(5, min(50, self.brush_size + 5))

    def detect_watermark_auto(self, sensitivity=0.7):
        h, w = self.image.shape[:2]
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

        edges = cv2.Canny(gray, 50, 150)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        dilated = cv2.dilate(edges, kernel, iterations=2)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilated, connectivity=8)

        candidates = []
        total_area = h * w

        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            if area < total_area * 0.001:
                continue
            if area > total_area * 0.3:
                continue
            aspect_ratio = bw / max(bh, 1)
            if aspect_ratio < 0.2 or aspect_ratio > 10:
                continue

            center_y = y + bh / 2
            pos_score = 0.0
            if center_y > h * 0.75:
                pos_score += 3.0
            elif center_y > h * 0.6:
                pos_score += 1.5
            elif center_y < h * 0.15:
                pos_score += 1.0

            center_x = x + bw / 2
            if center_x < w * 0.2 or center_x > w * 0.8:
                pos_score += 1.0

            edge_density = area / max(bw * bh, 1)
            density_score = edge_density * 2.0

            score = pos_score + density_score
            candidates.append({
                'x': x, 'y': y, 'w': bw, 'h': bh,
                'area': area, 'score': score,
                'center_x': center_x, 'center_y': center_y
            })

        candidates.sort(key=lambda c: c['score'], reverse=True)

        mask = np.zeros((h, w), dtype=np.uint8)
        top_n = max(1, int(len(candidates) * 0.3))
        selected = candidates[:top_n]

        for c in selected:
            pad = 5
            x1 = max(0, c['x'] - pad)
            y1 = max(0, c['y'] - pad)
            x2 = min(w, c['x'] + c['w'] + pad)
            y2 = min(h, c['y'] + c['h'] + pad)
            mask[y1:y2, x1:x2] = 255

        if mask.sum() > 0:
            kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        self.mask = mask
        return len(selected) > 0

    def remove_watermark(self, method='telea'):
        if self.mask is None or self.mask.sum() == 0:
            raise ValueError("请先选择水印区域")

        mask_binary = (self.mask > 0).astype(np.uint8) * 255

        if method == 'telea':
            result = cv2.inpaint(self.image, mask_binary, 3, cv2.INPAINT_TELEA)
        else:
            result = cv2.inpaint(self.image, mask_binary, 3, cv2.INPAINT_NS)

        return result

    def save_result(self, output_path):
        success = self._imwrite(str(output_path), self.result)
        if success:
            print(f"已保存到: {output_path}")
        else:
            print(f"保存失败: {output_path}")

    def process(self, output_path, method='telea', auto_detect=False):
        if auto_detect:
            print("正在自动检测水印区域...")
            has_selection = self.detect_watermark_auto()
            if has_selection:
                print(f"检测到水印区域")
            else:
                print("未能自动检测到水印，将使用手动选择模式")
                has_selection = self.select_region()
        else:
            has_selection = self.select_region()

        if not has_selection:
            print("未选择任何区域")
            return False

        print(f"正在使用 {method} 方法去除水印...")
        self.result = self.remove_watermark(method)

        self.save_result(output_path)

        self.show_comparison()

        return True

    def show_comparison(self):
        comparison = np.hstack([self.image, self.result])
        cv2.imshow("Before | After", comparison)
        print("按任意键关闭对比窗口")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    args = sys.argv[1:]
    auto_detect = False

    if '--auto' in args:
        auto_detect = True
        args.remove('--auto')

    if len(args) < 1:
        print("用法: python watermark_remover.py <图片路径> [输出路径] [--auto]")
        print("示例:")
        print("  python watermark_remover.py input.jpg output.jpg")
        print("  python watermark_remover.py input.jpg --auto  (自动检测水印)")
        print("\n提示: 也可以直接在代码中指定路径")
        sys.exit(1)

    input_path = Path(args[0])
    output_path = Path(args[1]) if len(args) > 1 else input_path.parent / f"{input_path.stem}_no_watermark{input_path.suffix}"

    print(f"输入图片: {input_path}")
    print(f"输出图片: {output_path}")
    if auto_detect:
        print("模式: 自动检测水印")

    try:
        remover = WatermarkRemover(input_path)
        remover.process(output_path, auto_detect=auto_detect)
        print("处理完成!")
    except Exception as e:
        print(f"错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
