#!/usr/bin/env python3
# description_background.py

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from PIL import Image
import json
import argparse
from pathlib import Path
from datetime import datetime
import hashlib
import sys
import os
import random
from tqdm import tqdm


class BackgroundDescriber:
    def __init__(self, model_path="/root/autodl-tmp/cache/hub/models/LLM-Research/gemma-3-4b-it", device="cuda:0"):
        """初始化背景描述器"""
        print("Loading Gemma-3-4b-it model for background description...")
        self.device = device
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map={"": device},
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            print(f"Gemma model loaded successfully on {device}")
            
        except Exception as e:
            print(f"Error loading Gemma model: {e}")
            raise

    def describe_background(self, image_path, bird_name):
        """用一句话描述修复的背景"""
        try:
            # 构建描述指令
            instruction = f"""请用一句话描述这个鸟类背景图像的自然环境，包括：
- 自然环境特征（如森林、湖泊、山脉等）
- 光照和时间条件（如早晨阳光、阴天等）
- 季节特征（如春天、秋天等）

用英文描述，简洁明了，直接输出描述文本："""
            
            inputs = self.tokenizer(instruction, return_tensors="pt", truncation=True, max_length=512)
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            description = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            description = description.replace(instruction, "").strip()
            
            # 清理输出
            description = self._clean_description(description)
            
            return description
            
        except Exception as e:
            print(f"Error describing background {image_path}: {e}")
            return self._generate_fallback_description(bird_name)

    def _clean_description(self, description):
        """清理描述文本"""
        import re
        # 移除可能的引导文本和引号
        description = re.sub(r'^(描述|Description|Prompt|背景描述|图像描述):\s*', '', description)
        description = re.sub(r'["""]', '', description)
        
        # 确保以句号结束
        if not description.endswith('.'):
            description = description + '.'
        
        return description.strip()

    def _generate_fallback_description(self, bird_name):
        """生成备用描述"""
        habitats = {
            'water': ["calm lake with reflections", "marsh with aquatic plants", "river with flowing water"],
            'forest': ["dense forest with trees", "woodland with undergrowth", "forest with fallen leaves"],
            'mountain': ["rocky mountain terrain", "alpine landscape", "mountain valley"],
            'grassland': ["open grassland with wildflowers", "meadow with tall grasses", "prairie landscape"],
            'coastal': ["sandy beach with waves", "rocky coastline", "coastal cliffs"]
        }
        
        # 根据鸟类名称猜测栖息地
        bird_lower = bird_name.lower()
        habitat_type = 'forest'  # 默认
        
        water_birds = ['duck', 'goose', 'swan', 'gull', 'tern', 'albatross']
        coastal_birds = ['gull', 'tern', 'plover', 'auklet']
        mountain_birds = ['eagle', 'hawk', 'falcon']
        
        for bird in water_birds:
            if bird in bird_lower:
                habitat_type = 'water'
                break
        for bird in coastal_birds:
            if bird in bird_lower:
                habitat_type = 'coastal'
                break
        for bird in mountain_birds:
            if bird in bird_lower:
                habitat_type = 'mountain'
                break
        
        habitat = random.choice(habitats[habitat_type])
        lighting = random.choice(["early morning light", "soft daylight", "golden hour sunlight"])
        season = random.choice(["spring", "summer", "autumn", "winter"])
        
        return f"{habitat}, {lighting}, {season}."

    def save_description_only(self, original_image_path, description, bird_name, output_dir):
        """只保存描述信息到JSON文件"""
        # 创建输出目录，使用完整的原始类别名称
        described_dir = Path(output_dir) / bird_name
        described_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成唯一文件名（基于原始图像文件名）
        original_filename = Path(original_image_path).stem
        filename = f"described_{original_filename}"
        
        # 保存描述信息到JSON
        description_data = {
            'bird_name': bird_name,
            'description': description,
            'original_image_path': str(original_image_path),
            'description_file': f"{filename}.json",
            'generated_at': datetime.now().isoformat(),
            'description_hash': hashlib.md5(description.encode()).hexdigest()[:8]
        }
        
        description_path = described_dir / f"{filename}.json"
        with open(description_path, 'w', encoding='utf-8') as f:
            json.dump(description_data, f, indent=2, ensure_ascii=False)
        
        return str(description_path)

    def process_backgrounds_directory(self, input_dir, output_dir):
        """处理整个目录的背景图像"""
        input_path = Path(input_dir)
        if not input_path.exists():
            print(f"Error: Input directory not found: {input_dir}")
            return
        
        # 查找所有背景图像，排除 .ipynb_checkpoints
        image_extensions = ['*.png', '*.jpg', '*.jpeg']
        image_files = []
        for ext in image_extensions:
            for file_path in input_path.rglob(ext):
                # 排除 .ipynb_checkpoints 目录中的文件
                if '.ipynb_checkpoints' not in str(file_path):
                    image_files.append(file_path)
        
        print(f"Found {len(image_files)} background images to process")
        
        results = {}
        
        # 使用tqdm进度条
        for image_path in tqdm(image_files, desc="Processing backgrounds", unit="image"):
            try:
                # 从路径推断鸟类名称（类别名称）
                bird_name = self._infer_bird_name_from_path(image_path)
                
                # 生成描述
                description = self.describe_background(image_path, bird_name)
                
                # 只保存描述信息到JSON文件
                desc_path = self.save_description_only(
                    image_path, description, bird_name, output_dir
                )
                
                if bird_name not in results:
                    results[bird_name] = []
                
                results[bird_name].append({
                    'original_path': str(image_path),
                    'description_path': desc_path,
                    'description': description
                })
                
            except Exception as e:
                print(f"\nError processing {image_path}: {e}")
                continue
        
        return results

    def _infer_bird_name_from_path(self, image_path):
        """从路径推断鸟类名称（类别名称）"""
        path_parts = str(image_path).split('/')
        
        # 查找包含鸟类名称的目录（通常是包含数字和点的目录名）
        for part in path_parts:
            # 跳过常见的目录名
            if part in ['images', 'backgrounds', 'described_backgrounds', 'cip_pad', 'CUB', 'root', 'autodl-tmp', 'dataset', '.ipynb_checkpoints']:
                continue
            
            # 检查是否是类似 "001.Black_footed_Albatross" 的格式
            if '.' in part and any(char.isdigit() for char in part):
                # 这就是我们要找的鸟类目录名
                return part
            
            # 如果部分看起来像鸟类名称（包含下划线或字母）
            if '_' in part or part.replace('_', ' ').replace('-', ' ').isalpha():
                return part
        
        # 如果无法推断，返回父目录名（通常是鸟类目录）
        parent_name = Path(image_path).parent.name
        if parent_name and parent_name not in ['images', 'backgrounds', 'described_backgrounds', 'cip_pad', 'CUB', 'root', 'autodl-tmp', 'dataset', '.ipynb_checkpoints']:
            return parent_name
        
        # 最后备选方案
        return "unknown_bird"


def main():
    parser = argparse.ArgumentParser(description='Describe repaired backgrounds using Gemma')
    
    parser.add_argument('--input_dir', default="/root/autodl-tmp/dataset/CUB/cip_pad",
                       help='Input directory containing background images')
    
    parser.add_argument('--output_dir', default="described_backgrounds",
                       help='Output directory for described backgrounds')
    
    parser.add_argument('--gemma_model_path', 
                       default="/root/autodl-tmp/cache/hub/models/LLM-Research/gemma-3-4b-it",
                       help='Path to Gemma model')
    
    parser.add_argument('--device', default="cuda:0",
                       help='Device to run the model on')
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化描述器
    try:
        describer = BackgroundDescriber(
            model_path=args.gemma_model_path,
            device=args.device
        )
    except Exception as e:
        print(f"Failed to initialize describer: {e}")
        sys.exit(1)
    
    # 处理背景图像
    print(f"Starting background description...")
    results = describer.process_backgrounds_directory(args.input_dir, args.output_dir)
    
    # 保存处理摘要
    summary = {
        'processed_at': datetime.now().isoformat(),
        'input_dir': args.input_dir,
        'output_dir': args.output_dir,
        'total_birds': len(results),
        'total_images': sum(len(images) for images in results.values()),
        'results': results
    }
    
    summary_path = output_dir / "description_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\nBackground description completed!")
    print(f"Output directory: {output_dir}")
    print(f"Summary saved to: {summary_path}")
    
    # 显示统计信息
    print(f"\nDescription Statistics:")
    for bird_name, images in results.items():
        print(f"  {bird_name}: {len(images)} images")


if __name__ == "__main__":
    main()