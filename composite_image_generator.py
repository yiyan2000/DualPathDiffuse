#!/usr/bin/env python3
# composite_sd_gemma.py

import torch
from diffusers import DiffusionPipeline
from transformers import AutoTokenizer, AutoModelForCausalLM
from PIL import Image, ImageOps
import json, argparse, random, hashlib, os
from pathlib import Path
from datetime import datetime
import gc


# -------------------
# Utils
# -------------------
def random_transform_foreground(img):
    """随机增强前景图像"""
    # 左右翻转
    if random.random() < 0.5:
        img = ImageOps.mirror(img)
    
    # 随机旋转 (-10° 到 +10°)
    angle = random.uniform(-10, 10)
    img = img.rotate(angle, expand=True, resample=Image.BICUBIC)
    
    return img

def overlay_image(bg, fg):
    bg = bg.convert("RGBA")
    fg = fg.convert("RGBA")
    fg = fg.resize(bg.size, Image.Resampling.LANCZOS)
    comp = Image.alpha_composite(bg, fg)
    return comp.convert("RGB")

def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def get_bird_category_name(fg_path):
    """从前景图片路径提取带编号的鸟类目录名"""
    parent_dir = fg_path.parent.name
    return parent_dir

def get_foreground_base_name(fg_path):
    """获取前景图片的基础名称（不含扩展名）"""
    return fg_path.stem

def find_similar_categories(bird_category, all_categories, max_similar=3):
    """找到与当前类别相似的类别"""
    current_name = " ".join(bird_category.split(".")[1:]).lower()
    similar_categories = []
    
    for category in all_categories:
        if category == bird_category:
            continue
            
        category_name = " ".join(category.split(".")[1:]).lower()
        
        # 简单的相似度计算：基于共同单词
        current_words = set(current_name.split())
        category_words = set(category_name.split())
        common_words = current_words.intersection(category_words)
        
        if len(common_words) > 0:
            similar_categories.append(category)
    
    # 随机选择最多max_similar个相似类别
    if len(similar_categories) > max_similar:
        similar_categories = random.sample(similar_categories, max_similar)
    
    return similar_categories


# -------------------
# Ecology-aware Gemma judgment
# -------------------
def gemma_check_background(model, tok, desc, bird, ecology, device):
    key = bird.replace(" ", "_")
    eco = ecology.get(key, {}).get(
        "ecology",
        "This species lives in natural terrestrial habitats."
    )

    prompt = f"""
Species ecology knowledge:
{eco}

Background: "{desc}"

Question:
Does this background match the natural habitat of {bird}?
Answer only "yes" or "no".
"""

    inp = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=6, temperature=0.1)
    text = tok.decode(out[0], skip_special_tokens=True).lower()
    return "yes" in text or "是" in text


# -------------------
# 加载所有背景prompt数据
# -------------------
def load_all_background_prompts(gen_background_text_dir):
    """加载所有batch JSON文件中的背景prompt"""
    all_prompts = {}
    
    # 查找所有batch JSON文件
    batch_files = list(Path(gen_background_text_dir).glob("batch*_verified_final.json"))
    print(f"Found {len(batch_files)} batch files")
    
    for batch_file in sorted(batch_files):
        try:
            with open(batch_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            print(f"Processing {batch_file.name}...")
            
            # 根据实际数据结构解析
            if isinstance(data, dict) and "root" in data:
                root_data = data["root"]
                if isinstance(root_data, list):
                    for item in root_data:
                        if isinstance(item, dict):
                            class_name = item.get("class_name", "")
                            prompts_list = item.get("prompts", [])
                            
                            if class_name and prompts_list:
                                if class_name not in all_prompts:
                                    all_prompts[class_name] = []
                                
                                # 提取所有有效的text prompt
                                for prompt_item in prompts_list:
                                    if isinstance(prompt_item, dict) and "text" in prompt_item:
                                        text = prompt_item["text"].strip()
                                        if text:
                                            all_prompts[class_name].append(text)
                                print(f"  Added {len(prompts_list)} prompts for {class_name}")
            
            # 如果上面的解析失败，尝试直接解析为列表
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        class_name = item.get("class_name", "")
                        prompts_list = item.get("prompts", [])
                        
                        if class_name and prompts_list:
                            if class_name not in all_prompts:
                                all_prompts[class_name] = []
                            
                            for prompt_item in prompts_list:
                                if isinstance(prompt_item, dict) and "text" in prompt_item:
                                    text = prompt_item["text"].strip()
                                    if text:
                                        all_prompts[class_name].append(text)
                            print(f"  Added {len(prompts_list)} prompts for {class_name}")
            
        except Exception as e:
            print(f"Error loading {batch_file}: {e}")
            continue
    
    # 统计信息
    total_prompts = sum(len(prompts) for prompts in all_prompts.values())
    print(f"Total prompts loaded: {total_prompts} from {len(all_prompts)} classes")
    
    return all_prompts

# -------------------
# 加载修复的背景数据
# -------------------
def load_described_backgrounds(described_backgrounds_dir, cip_pad_dir):
    """加载修复的背景图片和描述
    described_backgrounds_dir: JSON描述文件目录
    cip_pad_dir: 实际图片文件目录
    """
    backgrounds_data = {}
    
    # 查找所有JSON文件
    json_files = list(Path(described_backgrounds_dir).rglob("*.json"))
    print(f"Found {len(json_files)} described background JSON files")
    
    loaded_count = 0
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 获取描述
            description = data.get("description", data.get("prompt", ""))
            if not description:
                continue
            
            # 从JSON文件名提取图片文件名（去掉"described_"前缀）
            json_stem = json_file.stem
            if json_stem.startswith("described_"):
                image_base_name = json_stem[len("described_"):]
            else:
                image_base_name = json_stem
            
            # 在cip_pad目录中查找对应的图片文件
            image_path = None
            for ext in ['.png', '.jpg', '.jpeg']:
                # 在cip_pad目录的所有子目录中搜索
                potential_paths = list(Path(cip_pad_dir).rglob(f"{image_base_name}{ext}"))
                if potential_paths:
                    image_path = potential_paths[0]
                    break
            
            if image_path and image_path.exists():
                backgrounds_data[json_stem] = {
                    "image_path": image_path,
                    "description": description,
                    "source_file": json_file.name
                }
                loaded_count += 1
                # 显示前几个加载成功的文件作为示例
                if loaded_count <= 3:
                    print(f"  Loaded: {json_stem} -> {image_path.name}")
                    
        except Exception as e:
            # 静默处理错误
            continue
    
    print(f"Successfully loaded {loaded_count} described backgrounds with images")
    
    return backgrounds_data


# -------------------
# 从prompt数据库选择背景
# -------------------
def pick_background_from_prompts(bird_category, all_prompts):
    """从prompt数据库中选择背景"""
    if bird_category not in all_prompts:
        print(f"  No prompts found for {bird_category}")
        return None
    
    prompts = all_prompts[bird_category]
    if not prompts:
        print(f"  Empty prompts list for {bird_category}")
        return None
    
    print(f"  Found {len(prompts)} prompts for {bird_category}")
    
    # 直接从数据库中选择
    prompt_text = random.choice(prompts)
    
    print(f"  Selected prompt: {prompt_text[:80]}...")
    
    return {
        "prompt": prompt_text,
        "type": "prompt_db",
        "source": "prompt_database"
    }


# -------------------
# 从修复背景中选择背景
# -------------------
def pick_background_from_described(described_backgrounds, bird_name, gemma_m, gemma_t, ecology, device, max_trials=3, all_categories=None, all_prompts=None):
    """从修复背景中选择并进行ecology check，失败时尝试相似类别"""
    if not described_backgrounds:
        print(f"  No described backgrounds available")
        return None
    
    print(f"  Found {len(described_backgrounds)} described backgrounds, checking ecology...")
    
    # 随机选择背景进行ecology check
    background_keys = list(described_backgrounds.keys())
    random.shuffle(background_keys)
    
    checked_count = 0
    for attempt in range(min(max_trials, len(background_keys))):
        bg_key = background_keys[attempt]
        bg_data = described_backgrounds[bg_key]
        description = bg_data["description"]
        checked_count += 1
        
        print(f"  Attempt {attempt+1}: {description[:80]}...")
        
        # 进行ecology check
        ok = gemma_check_background(gemma_m, gemma_t, description, bird_name, ecology, device)
        if ok:
            print(f"  Ecology check passed ({checked_count} checked)")
            return {
                "type": "described_bg",
                "image_path": bg_data["image_path"],
                "prompt": description,
                "source_file": bg_data["source_file"],
                "source": "described_backgrounds"
            }
        else:
            print(f"  Ecology check failed")
    
    print(f"  No suitable described background found after {checked_count} attempts")
    
    # 如果ecology check失败，尝试从相似类别中选择
    if all_categories and all_prompts:
        print(f"  Trying similar categories for {bird_name}...")
        similar_categories = find_similar_categories(bird_name.replace(" ", "_"), all_categories)
        
        if similar_categories:
            print(f"  Found {len(similar_categories)} similar categories: {similar_categories}")
            
            # 从相似类别中随机选择背景
            for similar_category in similar_categories:
                if similar_category in all_prompts and all_prompts[similar_category]:
                    prompt_text = random.choice(all_prompts[similar_category])
                    print(f"  Selected from similar category {similar_category}: {prompt_text[:80]}...")
                    
                    return {
                        "prompt": prompt_text,
                        "type": "prompt_db_similar",
                        "source": f"prompt_database_similar_{similar_category}",
                        "similar_category": similar_category
                    }
    
    return None


# -------------------
# SD generation with diffusers
# -------------------
def generate_sd_bg(pipe, prompt, size):
    """生成背景图像，添加负面提示确保不生成鸟类"""
    generator = torch.Generator(device=pipe.device).manual_seed(random.randint(0, 2**32))
    
    # 负面提示确保不生成鸟类
    negative_prompt = "bird, birds, animal, animals, wildlife, creature, person, human, face, wings, feathers, nest"
    
    try:
        # 尝试SD3的参数
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=size,
            height=size,
            num_inference_steps=20,
            generator=generator
        )
    except:
        # 如果失败，尝试标准SD参数
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=size,
            height=size,
            num_inference_steps=20,
            guidance_scale=7.5,
            generator=generator
        )
    
    return result.images[0]


# -------------------
# Main
# -------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdp", default="/root/autodl-tmp/dataset/CUB/CUB_cdp", help="foreground dir (CUB foregrounds)")
    parser.add_argument("--cip_pad", default="/root/autodl-tmp/dataset/CUB/cip_pad", help="real background dir")
    parser.add_argument("--desc_json", default="/root/autodl-tmp/dataset/CUB/bird_ecology_priors.json", help="ecology prior json")
    parser.add_argument("--gen_background_text", default="/root/autodl-tmp/dataset/CUB/gen_background_text", help="generated background prompts dir")
    parser.add_argument("--described_backgrounds", default="/root/autodl-tmp/gemma_sd/described_backgrounds", help="described backgrounds dir")
    parser.add_argument("--output", default="composite_output")
    parser.add_argument("--sd_model", default="/root/autodl-tmp/AI-ModelScope/stable-diffusion-3___5-large")
    parser.add_argument("--gemma", default="/root/autodl-tmp/cache/hub/models/LLM-Research/gemma-3-4b-it")
    parser.add_argument("--per_img", type=int, default=3)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--sd_device", default="cuda:0", help="GPU for Stable Diffusion")
    parser.add_argument("--gemma_device", default="cuda:1", help="GPU for Gemma model")
    parser.add_argument("--prompt_db_ratio", type=float, default=0.3, help="Ratio of prompt database backgrounds")
    parser.add_argument("--described_bg_ratio", type=float, default=0.7, help="Ratio of described backgrounds")
    args = parser.parse_args()

    # 设置内存优化
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # 检查GPU可用性
    print(f"Available GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # 创建输出目录结构
    output_base = Path(args.output)
    output_base.mkdir(parents=True, exist_ok=True)
    
    # 创建图片和JSON文件的单独目录
    images_dir = output_base / "images"
    json_dir = output_base / "json_metadata"
    images_dir.mkdir(exist_ok=True)
    json_dir.mkdir(exist_ok=True)

    # load ecology prior
    try:
        with open(args.desc_json, 'r', encoding='utf-8') as f:
            ecology = json.load(f)
        print(f"Loaded ecology data for {len(ecology)} bird species")
    except Exception as e:
        print(f"Error loading ecology file: {e}")
        ecology = {}

    # 加载所有背景prompt数据
    print("Loading background prompts database...")
    all_prompts = load_all_background_prompts(args.gen_background_text)
    
    if not all_prompts:
        print("No prompts loaded! Please check the JSON file structure.")
        all_prompts = {}

    # 加载修复的背景数据 - 现在传入cip_pad目录作为图片搜索路径
    print("Loading described backgrounds...")
    described_backgrounds = load_described_backgrounds(args.described_backgrounds, args.cip_pad)

    # 获取所有类别列表
    all_categories = list(all_prompts.keys())

    # 统计信息
    total_prompt_bg = sum(len(prompts) for prompts in all_prompts.values())
    print(f"Background Sources Summary:")
    print(f"  Prompt database: {total_prompt_bg} prompts for {len(all_prompts)} bird categories")
    print(f"  Described backgrounds: {len(described_backgrounds)} backgrounds loaded")

    # 先加载Gemma到第二张卡
    print(f"Loading Gemma to {args.gemma_device}...")
    try:
        tok = AutoTokenizer.from_pretrained(args.gemma)
        gemma = AutoModelForCausalLM.from_pretrained(
            args.gemma, 
            dtype=torch.bfloat16,  # 修复torch_dtype警告
            device_map=args.gemma_device,
            trust_remote_code=True
        )
        print("Gemma loaded successfully")
    except Exception as e:
        print(f"Error loading Gemma: {e}")
        return

    # 然后加载SD到第一张卡
    print(f"Loading SD pipeline to {args.sd_device}...")
    try:
        sd_pipe = DiffusionPipeline.from_pretrained(
            args.sd_model,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        # 内存优化
        if hasattr(sd_pipe, 'enable_attention_slicing'):
            sd_pipe.enable_attention_slicing()
        if hasattr(sd_pipe, 'enable_memory_efficient_attention'):
            sd_pipe.enable_memory_efficient_attention()
        if hasattr(sd_pipe, 'enable_vae_slicing'):
            sd_pipe.enable_vae_slicing()
        
        sd_pipe = sd_pipe.to(args.sd_device)
        print("SD pipeline loaded successfully")
        
    except Exception as e:
        print(f"Error loading SD model: {e}")
        return

    # 查找前景图像
    fg_paths = list(Path(args.cdp).rglob("*.png"))
    print(f"Found {len(fg_paths)} foregrounds")

    # 统计使用的背景类型
    background_stats = {"prompt_db": 0, "described_bg": 0, "prompt_db_similar": 0}

    for fg_idx, fg in enumerate(fg_paths):
        # 获取带编号的鸟类目录名
        bird_category = get_bird_category_name(fg)
        # 提取鸟类名称（去掉编号）
        bird_name = " ".join(bird_category.split(".")[1:]).replace("_", " ")
        # 获取前景基础名称
        fg_base_name = get_foreground_base_name(fg)
        
        print(f"{bird_category} ({fg_idx+1}/{len(fg_paths)})")
        
        # 为每个鸟类创建单独的目录（使用带编号的目录名）
        bird_images_dir = images_dir / bird_category
        bird_json_dir = json_dir / bird_category
        bird_images_dir.mkdir(parents=True, exist_ok=True)
        bird_json_dir.mkdir(parents=True, exist_ok=True)

        for i in range(args.per_img):
            try:
                # 选择背景方法 - 优先尝试修复背景
                rand_val = random.random()
                bg = None
                bg_type = None
                
                # 优先尝试修复背景（70%概率）
                if rand_val < args.described_bg_ratio and described_backgrounds:
                    bg = pick_background_from_described(
                        described_backgrounds, bird_name, gemma, tok, ecology, args.gemma_device,
                        all_categories=all_categories, all_prompts=all_prompts
                    )
                    if bg:
                        bg_type = bg["type"]
                        if bg_type == "described_bg":
                            background_stats["described_bg"] += 1
                        elif bg_type == "prompt_db_similar":
                            background_stats["prompt_db_similar"] += 1
                
                # 如果修复背景失败，尝试prompt数据库
                if not bg and all_prompts:
                    bg = pick_background_from_prompts(bird_category, all_prompts)
                    if bg:
                        bg_type = "prompt_db"
                        background_stats["prompt_db"] += 1

                # 如果两种来源都失败，跳过这个图像
                if not bg:
                    print(f"  No suitable background found for {bird_category}, skipping...")
                    continue

                # 根据选择的背景类型处理
                if bg_type in ["prompt_db", "prompt_db_similar"]:
                    # 使用prompt数据库中的描述生成背景
                    desc = bg["prompt"]
                    bg_img = generate_sd_bg(sd_pipe, desc, args.size)
                    bg_source = bg["source"]
                    if "similar_category" in bg:
                        bg_source += f" (from {bg['similar_category']})"
                    
                elif bg_type == "described_bg":
                    # 使用修复的背景图片
                    bg_img = Image.open(bg["image_path"]).convert("RGB")
                    bg_img = bg_img.resize((args.size, args.size), Image.Resampling.LANCZOS)
                    desc = bg["prompt"]
                    bg_source = f"described_backgrounds/{bg['source_file']}"

                # 加载前景并进行随机增强
                fg_img = Image.open(fg).convert("RGBA")
                fg_img = random_transform_foreground(fg_img)

                # 合成图像
                comp = overlay_image(bg_img, fg_img)

                # 生成文件名：前景名称_数字
                image_filename = f"{fg_base_name}_{i+1}.png"
                image_path = bird_images_dir / image_filename
                comp.save(image_path)

                # 保存JSON元数据
                json_filename = f"{fg_base_name}_{i+1}.json"
                json_path = bird_json_dir / json_filename
                
                meta = {
                    "bird_category": bird_category,
                    "bird_name": bird_name,
                    "foreground_path": str(fg),
                    "foreground_name": fg_base_name,
                    "background_type": bg_type,
                    "background_source": bg_source,
                    "prompt": desc,
                    "image_size": args.size,
                    "composite_image": str(image_path.relative_to(output_base)),
                    "generated_at": datetime.now().isoformat(),
                    "foreground_transform": "mirror and rotation applied"
                }
                
                if "similar_category" in bg:
                    meta["similar_category"] = bg["similar_category"]
                
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)

                print(f"{bird_category}/{image_filename} [{bg_type}] - Source: {bg_source}")
                
                # 定期清理内存
                if (fg_idx * args.per_img + i + 1) % 10 == 0:
                    clear_memory()
                
            except Exception as e:
                print(f"Failed to process {fg} attempt {i}: {e}")
                continue

    # 保存生成摘要
    summary = {
        "generated_at": datetime.now().isoformat(),
        "total_foregrounds": len(fg_paths),
        "images_per_foreground": args.per_img,
        "background_sources_ratio": {
            "prompt_database": args.prompt_db_ratio,
            "described_backgrounds": args.described_bg_ratio
        },
        "background_usage_stats": background_stats,
        "prompts_loaded": len(all_prompts) if all_prompts else 0,
        "described_backgrounds_loaded": len(described_backgrounds) if described_backgrounds else 0,
        "output_structure": {
            "base_dir": str(output_base),
            "images_dir": "images/",
            "json_dir": "json_metadata/",
            "bird_categories": "numbered bird directories (e.g., 001.Black_footed_Albatross)"
        }
    }
    
    summary_path = output_base / "generation_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"All done! Output structure:")
    print(f"Base directory: {output_base}")
    print(f"Images: {output_base}/images/[number.bird_category]/")
    print(f"JSON metadata: {output_base}/json_metadata/[number.bird_category]/")
    print(f"Summary: {summary_path}")
    print(f"Background Usage Statistics:")
    print(f"  Prompt Database: {background_stats['prompt_db']}")
    print(f"  Described Backgrounds: {background_stats['described_bg']}")
    print(f"  Similar Category Prompts: {background_stats['prompt_db_similar']}")


if __name__ == "__main__":
    main()