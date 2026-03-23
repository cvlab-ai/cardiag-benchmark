import torch
from torch.utils.data import Dataset
import numpy as np
from scipy.ndimage import gaussian_filter

class RRTDataset(Dataset):
    def __init__(self, num_samples=1000, img_size=512, max_classes=16):
        self.num_samples = num_samples
        self.img_size = img_size
        self.max_classes = max_classes
        
    def __len__(self):
        return self.num_samples
        
    def _grow_rrt(self):
        root = np.array([self.img_size // 2, 50.0])
        nodes = [{'pos': root, 'parent': -1, 'children': [], 'radius': 0.0, 'depth': 0}]
        
        step_size = np.random.uniform(5.0, 12.0)
        max_nodes = np.random.randint(300, 600)
        
        center_x = self.img_size / 2
        center_y = self.img_size / 2 + 50
        std_dev_x = self.img_size / 4
        std_dev_y = self.img_size / 3
        
        for _ in range(max_nodes * 5):
            if len(nodes) >= max_nodes:
                break
                
            rand_x = np.random.normal(center_x, std_dev_x)
            rand_y = np.random.normal(center_y, std_dev_y)
            rand_pos = np.array([rand_x, rand_y])
            if not (10 < rand_pos[0] < self.img_size-10 and 10 < rand_pos[1] < self.img_size-10):
                continue
            node_positions = np.array([n['pos'] for n in nodes])
            dists = np.linalg.norm(node_positions - rand_pos, axis=1)
            nearest_idx = np.argmin(dists)
            nearest_pos = nodes[nearest_idx]['pos']
            direction = rand_pos - nearest_pos
            dist_to_rand = np.linalg.norm(direction)
            
            if dist_to_rand < 1e-3: 
                continue
                
            direction = direction / dist_to_rand
            
            jitter = np.random.uniform(-0.15, 0.15, 2)
            direction = direction + jitter
            direction = direction / np.linalg.norm(direction)
            
            new_pos = nearest_pos + direction * step_size
            dists_to_new = np.linalg.norm(node_positions - new_pos, axis=1)
            if np.any(dists_to_new < step_size * 0.8):
                continue # Too crowded, reject this branch
            new_idx = len(nodes)
            nodes[nearest_idx]['children'].append(new_idx)
            nodes.append({
                'pos': new_pos, 
                'parent': nearest_idx, 
                'children': [], 
                'radius': 0.0,
                'depth': nodes[nearest_idx]['depth'] + 1
            })

        murray_power = np.random.uniform(2.5, 2.8) 
        
        def calc_radius(idx):
            if not nodes[idx]['children']:
                nodes[idx]['radius'] = np.random.uniform(0.4, 0.9) 
                return nodes[idx]['radius']
            
            sum_powers = sum(calc_radius(c)**murray_power for c in nodes[idx]['children'])
            nodes[idx]['radius'] = sum_powers ** (1.0 / murray_power)
            return nodes[idx]['radius']
            
        calc_radius(0)
        return nodes

    def __getitem__(self, idx):
        import cv2
        nodes = self._grow_rrt()
        img = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        label_mask = np.zeros((self.img_size, self.img_size), dtype=np.int32) 
        
        max_depth = max(n['depth'] for n in nodes) if nodes else 1
        
        for i, node in enumerate(nodes):
            if node['parent'] != -1:
                p1 = tuple(nodes[node['parent']]['pos'].astype(int))
                p2 = tuple(node['pos'].astype(int))
                
                thickness = max(1, int(round(node['radius'] * 2.5)))
                intensity = min(1.0, 0.4 + (node['radius'] / 8.0))
                
                cv2.line(img, p1, p2, color=intensity, thickness=thickness, lineType=cv2.LINE_AA)
                
                class_idx = 1 + int((node['depth'] / max_depth) * (self.max_classes - 2))
                class_idx = np.clip(class_idx, 1, self.max_classes - 1)
                
                cv2.line(label_mask, p1, p2, color=int(class_idx), thickness=thickness)

        img = gaussian_filter(img, sigma=1.0)
        noise = np.random.normal(0, 0.1, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 1)

        label_tensor = torch.zeros((self.max_classes, self.img_size, self.img_size), dtype=torch.float32)
        label_mask_t = torch.from_numpy(label_mask).long() 
        label_tensor.scatter_(0, label_mask_t.unsqueeze(0), 1.0)
        
        img_tensor = torch.from_numpy(img).unsqueeze(0)
        img_tensor = img_tensor.repeat(3, 1, 1)
        
        return {
            "conditioned_input": img_tensor,
            "label": label_tensor,
            "side": torch.ones_like(img_tensor)
        }
