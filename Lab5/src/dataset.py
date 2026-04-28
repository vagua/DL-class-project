import os
import cv2
import numpy as np
import torch
import torch.utils.data as DataLoader
import albumentations as A
from src.config import VOC_IMG_MEAN, VOC_IMG_STD, YOLO_IMG_DIM, ANCHORS, GRID_SIZES
import random

train_data_pipelines = A.Compose([
    A.RandomSizedBBoxSafeCrop(
        width=YOLO_IMG_DIM, 
        height=YOLO_IMG_DIM, 
        erosion_rate=0,
        p=0.3
    ),
    A.Resize(YOLO_IMG_DIM, YOLO_IMG_DIM),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.Rotate(limit=10, p=0.3, border_mode=cv2.BORDER_CONSTANT),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3),
    A.RandomBrightnessContrast(p=0.2),
    A.CoarseDropout(max_holes=8, max_height=32, max_width=32, fill_value=0, p=0.3),
    A.Normalize(mean=VOC_IMG_MEAN, std=VOC_IMG_STD),
    A.pytorch.ToTensorV2(),
], bbox_params=A.BboxParams(
    format='pascal_voc',
    label_fields=['cls_labels']
))

test_data_pipelines = A.Compose([
    A.Resize(height=YOLO_IMG_DIM, width=YOLO_IMG_DIM),
    A.Normalize(mean=VOC_IMG_MEAN, std=VOC_IMG_STD),
    A.pytorch.ToTensorV2(),
],
    bbox_params=A.BboxParams(format='pascal_voc', label_fields=['cls_labels'])
)

class VocDetectorDataset(DataLoader.Dataset):
    image_size = YOLO_IMG_DIM
    def __init__(
        self,
        root_img_dir,
        dataset_file,
        train,
        contain_labels=True,
        num_classes=20,
        grid_sizes=[13, 26, 52],
        transform=None,
        return_image_id=False,
        encode_target=True,
        p_mosaic=0.5, # 執行 Mosaic 的機率
        p_mixup=0.3,  # 執行 MixUp 的機率
    ):
        print("Initializing dataset")
        self.root = root_img_dir
        self.contain_labels = contain_labels
        self.train = train
        self.transform = transform if transform is not None else test_data_pipelines
        self.fnames = []
        self.boxes = []
        self.labels = []
        self.grid_sizes = grid_sizes
        self.num_classes = num_classes
        self.return_image_id = return_image_id
        self.encode_target = encode_target
        
        self.p_mosaic = p_mosaic if self.train else 0.0 # 只在訓練時啟用
        self.p_mixup = p_mixup if self.train else 0.0   # 只在訓練時啟用
        # 確保機率總和 <= 1
        if self.p_mosaic + self.p_mixup > 1.0:
            print("Warning: Mosaic and MixUp probabilities sum to > 1.0. Scaling down.")
            total_p = self.p_mosaic + self.p_mixup
            self.p_mosaic = self.p_mosaic / total_p
            self.p_mixup = self.p_mixup / total_p
        
        with open(dataset_file) as f:
            lines = f.readlines()

        for line in lines:
            if self.contain_labels == False:
                continue
            split_line = line.strip().split()
            self.fnames.append(split_line[0])
            num_boxes = (len(split_line) - 1) // 5
            box = []
            label = []
            for i in range(num_boxes):
                x1 = float(split_line[1 + 5 * i])
                y1 = float(split_line[2 + 5 * i])
                x2 = float(split_line[3 + 5 * i])
                y2 = float(split_line[4 + 5 * i])
                c = split_line[5 + 5 * i]
                box.append([x1, y1, x2, y2])
                label.append(int(c)) # Background is not included, so labels are 0-indexed
            self.boxes.append(box)
            self.labels.append(label)
        self.num_samples = len(self.boxes)
    def _compute_iou_wh(self, w1, h1, w2, h2):
        """
        Compute IoU between two boxes given only width and height.
        Assumes boxes are centered at the same point.
        This function is used for bbox assignment to anchors.
        """
        intersection = min(w1, w2) * min(h1, h2)
        union = w1 * h1 + w2 * h2 - intersection
        iou = intersection / (union + 1e-16)
        return iou.item()
    def from_cxcy_to_gridxy(self, cx, cy, grid_size, image_size):
        """
        Convert center coordinates (cx, cy) to grid cell coordinates (grid_x, grid_y)
        and normalized coordinates (tx, ty) within the grid cell.
        """
        stride_x = image_size[0] / grid_size
        stride_y = image_size[1] / grid_size
        grid_x, tx = divmod(cx, stride_x)
        grid_y, ty = divmod(cy, stride_y)
        grid_x = int(grid_x)
        grid_y = int(grid_y)
        tx, ty = tx / stride_x, ty / stride_y #normalize tx, ty to [0, 1]
        return grid_x, grid_y, tx, ty

    def encoder(self, image, boxes:list, labels:list):
        """
        Encode ground truth boxes and labels into YOLO target format.
        
        Args:
            boxes: List of boxes in format [x1, y1, x2, y2], normalized to [0, 1]
            labels: List of class labels (1-indexed, 0 is background)
        
        Returns:
            target_boxes: List of 3 tensors, shape [grid_size, grid_size, 3, 4]
                        Format: [tx, ty, tw, th]
            target_cls: List of 3 tensors, shape [grid_size, grid_size, 3, num_classes]
                    One-hot encoded class labels
            target_obj: List of 3 tensors, shape [grid_size, grid_size, 3]
                    Objectness mask (1 if object present, 0 otherwise)
        """
        num_scales = len(self.grid_sizes)
        image_height, image_width = image.shape[1], image.shape[2]
        # Initialize target tensors
        target_boxes = [torch.zeros(gs, gs, 3, 4) for gs in self.grid_sizes]
        target_cls = [torch.zeros(gs, gs, 3, self.num_classes) for gs in self.grid_sizes]
        target_obj = [torch.zeros(gs, gs, 3) for gs in self.grid_sizes]
        anchors = torch.tensor(ANCHORS)  # Shape: [3, 3, 2]
        assert len(boxes) == len(labels), "Mismatch between boxes and labels length"
        for box, label in zip(boxes, labels):
            # Convert box to center format
            x1, y1, x2, y2 = box # haven't normalized yet!!!!!!
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w = (x2 - x1) / image_width #normalize w to [0, 1]
            h = (y2 - y1) / image_height #normalize h to [0, 1]
            assert 0 < w <= 1.0 and 0 < h <= 1.0, f"Box width and height must be in (0, 1]. Got w: {w}, h: {h}"
            #find best anchor
            best_iou = -1
            best_scale_idx = None
            best_anchor_idx = None
            for scale_idx in range(num_scales):
                grid_size = self.grid_sizes[scale_idx]
                grid_x, grid_y, tx, ty = self.from_cxcy_to_gridxy(cx, cy, grid_size, (image_width, image_height))
                for anchor_idx in range(anchors.shape[1]):
                    anchor_w, anchor_h = anchors[scale_idx, anchor_idx]
                    iou = self._compute_iou_wh(w, h, anchor_w, anchor_h)
                    # Check if this anchor is better and not already occupied
                    if iou > best_iou and target_obj[scale_idx][grid_y, grid_x, anchor_idx] == 0:
                        best_iou = iou
                        best_scale_idx = scale_idx
                        best_anchor_idx = anchor_idx
        
            assert best_scale_idx is not None, "No suitable anchor found for box."
            
            # Encode target
            grid_size = self.grid_sizes[best_scale_idx]
            grid_x, grid_y, tx, ty = self.from_cxcy_to_gridxy(cx, cy, grid_size, (image_width, image_height))
            target_boxes[best_scale_idx][grid_y, grid_x, best_anchor_idx] = torch.tensor([tx, ty, w, h]) # Store absolute cx, cy, w, h for loss calculation
            target_cls[best_scale_idx][grid_y, grid_x, best_anchor_idx, int(label)] = 1.0
            target_obj[best_scale_idx][grid_y, grid_x, best_anchor_idx] = 1.0 # There is an object


        # Combine targets into a single structure
        assert len(boxes) == sum([target_obj[scale].sum() for scale in range(num_scales)]), f"Some boxes were not assigned to any scale.{len(boxes)} vs {[target_obj[scale].sum() for scale in range(num_scales)]}, best idxs: {best_idxs}"
        obj_mask = sum(obj_mask.sum() for obj_mask in target_obj)
        assert obj_mask > 0, "No objects were assigned in the target encoding."
        final_target = []
        for index in range(num_scales):
            final_target.append(torch.cat((target_boxes[index], target_obj[index].unsqueeze(-1), target_cls[index]), dim=-1))
        return final_target

    # === 新增輔助函式：載入單張圖 ===
    def _load_image_and_boxes(self, idx):
        """ 載入單張原始圖片和 boxes (未經 transform) """
        fname = self.fnames[idx]
        img = cv2.imread(os.path.join(self.root + fname))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if not self.contain_labels:
            return img, [], [] # 返回空列表
            
        boxes = self.boxes[idx]
        labels = self.labels[idx]
        return img, boxes, labels

    # === 新增輔助函式：Mosaic ===
    def _load_mosaic(self, idx):
        """ 載入 4 張圖並組合成 Mosaic """
        # 決定 Mosaic 畫布的中心點
        center_x = int(random.uniform(self.image_size // 2, self.image_size * 1.5))
        center_y = int(random.uniform(self.image_size // 2, self.image_size * 1.5))

        # 隨機選取 3 張
        indices = [idx] + [random.randint(0, self.num_samples - 1) for _ in range(3)]
        
        mosaic_img = np.full(
            (self.image_size * 2, self.image_size * 2, 3), 128, dtype=np.uint8
        )
        mosaic_boxes = []
        mosaic_labels = []

        for i, index in enumerate(indices):
            img, boxes, labels = self._load_image_and_boxes(index)
            h, w, _ = img.shape
            
            # 放置影像
            if i == 0:  # Top-left
                x1a, y1a = max(center_x - w, 0), max(center_y - h, 0)
                x2a, y2a = center_x, center_y
                x1b, y1b = w - (x2a - x1a), h - (y2a - y1a)
                x2b, y2b = w, h
            elif i == 1:  # Top-right
                x1a, y1a = center_x, max(center_y - h, 0)
                x2a, y2a = min(center_x + w, self.image_size * 2), center_y
                x1b, y1b = 0, h - (y2a - y1a)
                x2b, y2b = (x2a - x1a), h
            elif i == 2:  # Bottom-left
                x1a, y1a = max(center_x - w, 0), center_y
                x2a, y2a = center_x, min(center_y + h, self.image_size * 2)
                x1b, y1b = w - (x2a - x1a), 0
                x2b, y2b = w, (y2a - y1a)
            elif i == 3:  # Bottom-right
                x1a, y1a = center_x, center_y
                x2a, y2a = min(center_x + w, self.image_size * 2), min(center_y + h, self.image_size * 2)
                x1b, y1b = 0, 0
                x2b, y2b = (x2a - x1a), (y2a - y1a)
                
            # 貼上影像
            mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            
            # 調整 Bounding Box 座標
            pad_x = x1a - x1b
            pad_y = y1a - y1b
            for box, label in zip(boxes, labels):
                x1, y1, x2, y2 = box
                # 將 box 座標平移到 Mosaic 畫布上
                new_x1 = np.clip(x1 + pad_x, x1a, x2a)
                new_y1 = np.clip(y1 + pad_y, y1a, y2a)
                new_x2 = np.clip(x2 + pad_x, x1a, x2a)
                new_y2 = np.clip(y2 + pad_y, y1a, y2a)

                # 剔除太小的 box
                if (new_x2 - new_x1) > 2 and (new_y2 - new_y1) > 2:
                    mosaic_boxes.append([new_x1, new_y1, new_x2, new_y2])
                    mosaic_labels.append(label)

        return mosaic_img, mosaic_boxes, mosaic_labels

    # === 新增輔助函式：MixUp ===
    def _load_mixup(self, idx):
        """ 載入 2 張圖並執行 MixUp """
        # 載入兩張圖（原始大小）
        img1, boxes1, labels1 = self._load_image_and_boxes(idx)
        idx2 = random.randint(0, self.num_samples - 1)
        img2, boxes2, labels2 = self._load_image_and_boxes(idx2)

        # 為了 MixUp，我們先將兩張圖都 resize 到目標大小
        # 注意：這裡我們「暫時」使用 test_data_pipelines (只 resize+normalize)
        # 這是為了確保兩張圖在混合前大小一致
        # 理想情況下，應該有一個 "pre_mixup_transform"
        # 但為了簡單起見，我們先用 test_data_pipelines
        # 並且在混合後，我們會再次傳入 self.transform 進行隨機翻轉等
        
        # 建立一個只 Resize 的 transform
        resize_transform = A.Compose([
            A.Resize(height=self.image_size, width=self.image_size)
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['cls_labels']))

        tr1 = resize_transform(image=img1, bboxes=boxes1, cls_labels=labels1)
        img1_resized, boxes1_resized, labels1_resized = tr1['image'], tr1['bboxes'], tr1['cls_labels']
        
        tr2 = resize_transform(image=img2, bboxes=boxes2, cls_labels=labels2)
        img2_resized, boxes2_resized, labels2_resized = tr2['image'], tr2['bboxes'], tr2['cls_labels']

        # 混合比例
        lam = np.random.beta(1.5, 1.5)
        
        # 混合影像
        mixup_img = (img1_resized * lam + img2_resized * (1. - lam)).astype(np.uint8)
        
        # 合併 boxes 和 labels
        mixup_boxes = list(boxes1_resized) + list(boxes2_resized)
        mixup_labels = list(labels1_resized) + list(labels2_resized)
        
        # TODO: MixUp 嚴格來說需要混合標籤 (soft labels)
        # 但在 YOLO 中，一種常見的簡化是只合併 boxes，並依賴後續的 loss 計算
        # 這裡我們先採用簡化的「合併」
        
        return mixup_img, mixup_boxes, mixup_labels
    
    def __getitem__(self, idx):
        
        img, boxes, labels = None, None, None
        
        # 隨機決定要用哪種擴增
        rand_val = random.random()
        
        if self.train and rand_val < self.p_mosaic:
            # --- 1. 執行 Mosaic ---
            # 這裡的 try...except 是為了防止 mosaic 意外失敗
            try:
                img, boxes, labels = self._load_mosaic(idx)
            except Exception as e:
                print(f"Error in Mosaic loading index {idx}: {e}. Falling back to normal load.")
                img, boxes, labels = self._load_image_and_boxes(idx)
        
        elif self.train and rand_val < (self.p_mosaic + self.p_mixup):
            # --- 2. 執行 MixUp ---
            try:
                img, boxes, labels = self._load_mixup(idx)
            except Exception as e:
                print(f"Error in MixUp loading index {idx}: {e}. Falling back to normal load.")
                img, boxes, labels = self._load_image_and_boxes(idx)

        else:
            # --- 3. 正常載入 (Normal) ---
            img, boxes, labels = self._load_image_and_boxes(idx)

        # --- 套用 Albumentations transform ---
        # (包含 Resize, Flip, Normalize, ToTensorV2)
        if not self.contain_labels:
            transformed = self.transform(image=img)
            transformed_image = transformed['image']
            return (transformed_image,)

        try:
            transformed = self.transform(
                image=img, bboxes=boxes, cls_labels=labels
            )
            transformed_image = transformed['image']
            transformed_bboxes = transformed['bboxes']
            transformed_labels = transformed['cls_labels']
            
            # Mosaic/MixUp 後可能沒有 boxes
            # if len(transformed_bboxes) == 0:
            #     print(f"Warning: No bounding boxes after transform for index {idx}.")
            #     # 如果沒有 box，我們遞歸調用 __getitem__ 獲取另一個樣本
            #     return self.__getitem__(random.randint(0, self.num_samples - 1))

        except Exception as e:
            print(f"Error processing index {idx} after aug (Mosaic/MixUp/Normal): {e}")
            print("Using fallback: No augmentation.")
            img, boxes, labels = self._load_image_and_boxes(idx) # 重新載入原始圖
            transformed = test_data_pipelines(
                image=img, bboxes=boxes, cls_labels=labels
            )
            transformed_image = transformed['image']
            transformed_bboxes = transformed['bboxes']
            transformed_labels = transformed['cls_labels']

        # --- 執行 Encoder ---
        if self.encode_target:
            # 如果 augment 後沒有 box，我們就重新抓取一個樣本
            # 這是為了避免空的 target 傳入 loss function
            if len(transformed_bboxes) == 0:
                # print(f"Retrying index {idx} due to 0 boxes after aug.")
                return self.__getitem__(random.randint(0, self.num_samples - 1))
                
            assert len(transformed_bboxes) == len(transformed_labels), "Mismatch after final transform"
            
            target = self.encoder(
                transformed_image,  transformed_bboxes, transformed_labels
            )
            return transformed_image, target
        else:
            # Return raw boxes and labels if not encoding
            return transformed_image, transformed_bboxes, transformed_labels

    def __len__(self):
        return len(self.fnames)
    
    
    
def collate_fn(batch):
    images = []
    if len(batch[0]) == 2: #train
        targets_list = [[] for _ in range(len(GRID_SIZES))]  # for each scale
        for image, target in batch:
            images.append(image)
            for scale_idx in range(len(GRID_SIZES)):
                targets_list[scale_idx].append(target[scale_idx])
        targets = [torch.stack(tgt_scale, dim=0) for tgt_scale in targets_list]
        images = torch.stack(images, dim=0)
        return images, targets
    elif len(batch[0]) == 3:
        target_list = []
        for image, boxes, labels in batch:
            images.append(image)
            instances = []
            for box, label in zip(boxes, labels):
                target_instance = box
                target_instance.append(int(label))
                instances.append(target_instance)
            target_list.append(instances)
        images = torch.stack(images, dim=0)
        return images, target_list
    else:
        pass