import json
import os
import base64
import requests
import time
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import io

# =========================================================
# 远程 llama.cpp Qwen3.5-122B 配置
# =========================================================
API_URL = "http://222.30.251.243:5000/v1/chat/completions"
MODEL_NAME = "Qwen3.5-122B-A10B-BF16.gguf"

# ===================== 你的路径 ======================
IMAGE_DIR = "/home/qjn/LAE-DINO/data/LAE-FOD/Xview/train_images_1024_05"
CATEGORY_PATH = "/home/qjn/LAE-DINO/data/LAE-80C/LAE-80C-benchmark_categories.json"
COCO_PATH = "/home/qjn/LAE-DINO/data/LAE-FOD/Xview/processed_LAE-1M_Xview_train_1024_05.json"

OUTPUT_FILE = "/home/qjn/LAE-FOD-Xview.json"

# =========================================================
# 并发配置
# =========================================================
MAX_WORKERS = 4
MAX_TOKENS_DETECT  = 32    # detect只需返回1-3个词，32个token绰绰有余
MAX_TOKENS_CAPTION = 512   # caption 3-5句话，256足够，远不需要1024
REQUEST_TIMEOUT = 200

# =========================================================
# 每个线程独立一个 Session（避免连接竞争）
# =========================================================
_thread_local = threading.local()

def get_session():
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session

# =========================================================
# 线程安全工具
# =========================================================
print_lock = threading.Lock()
results_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)

# =========================================================
# 加载类别
# =========================================================
def load_categories(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    categories = []
    for item in data:
        if isinstance(item, list):
            categories.append(item[0])
        else:
            categories.append(item)
    return categories

# =========================================================
# 加载COCO（已修复 KeyError 问题！）
def load_coco(path):
    with open(path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    img_name2info = {img["file_name"]: img for img in coco["images"]}
    img_id2info = {img["id"]: img for img in coco["images"]}
    cat_info = {cat["id"]: cat["name"] for cat in coco["categories"]}

    # 打印一下有效类别ID，方便你排查数据问题
    print(f"✅ COCO 有效类别 ID: {sorted(cat_info.keys())}")

    img2ann = {}

    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        cat_id = ann["category_id"]

        # 核心修复：跳过不存在的 category_id，避免 KeyError
        if cat_id not in cat_info:
            print(f"⚠️ 跳过无效标注：图片ID {img_id}，不存在的类别ID {cat_id}")
            continue

        if img_id not in img_id2info:
            print(f"⚠️ 跳过无效标注：不存在的图片ID {img_id}")
            continue

        fname = img_id2info[img_id]["file_name"]
        img2ann.setdefault(fname, []).append({
            "bbox": ann["bbox"],
            "category": cat_info[cat_id]
        })

    return img_name2info, img2ann

# =========================================================
# bbox -> position
# =========================================================
def get_position(x, y, w, h, W, H):
    cx = x + w / 2
    cy = y + h / 2
    h_pos = "left" if cx < W / 3 else "right" if cx > 2 * W / 3 else "center"
    v_pos = "top" if cy < H / 3 else "bottom" if cy > 2 * H / 3 else "middle"
    return f"{v_pos}-{h_pos}"

# =========================================================
# 图片转base64
# =========================================================
def image_to_base64(img_path):
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        max_size = 1024
        w, h = img.size
        if max(img.size) > max_size:
            scale = max_size / max(img.size)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

# =========================================================
# 带重试的生成函数（线程安全版）
# =========================================================
def generate(prompt, image_path, b64img=None, filename="", step="", max_tokens=MAX_TOKENS_CAPTION):
    if b64img is None:
        b64img = image_to_base64(image_path)

    # ========== 打印提示词 ==========
    safe_print(f"\n{'='*60}")
    safe_print(f"[{filename}] STEP: {step}")
    safe_print(f"{'─'*60}")
    safe_print(f"PROMPT:\n{prompt}")
    safe_print(f"{'='*60}\n")
    # ==================================

    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64img}"}}
    ]

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False
    }

    session = get_session()

    for attempt in range(3):
        try:
            resp = session.post(API_URL, json=payload, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            result = resp.json()["choices"][0]["message"]["content"].strip()
            safe_print(f"[{filename}] {step} → RESPONSE: {result[:120]}{'...' if len(result) > 120 else ''}")
            return result
        except Exception as e:
            safe_print(f"[{filename}] {step} attempt {attempt+1}/3 failed: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)
    return ""

# =========================================================
# 检测补充物体
# =========================================================
def detect_additional_objects(image_path, category_vocab, coco_categories, b64img, filename):
    vocab_text = ", ".join(category_vocab)
    coco_text = ", ".join(coco_categories) if coco_categories else "NONE"

    prompt = f"""Identify visible objects from this vocabulary not in COCO.
Vocab: {vocab_text}
COCO: {coco_text}
Output 1-3 objects or NONE."""

    res = generate(prompt, image_path, b64img, filename=filename, step="DETECT_ADDITIONAL", max_tokens=MAX_TOKENS_DETECT)
    if not res or "NONE" in res.upper():
        return []

    objs = [
        o.strip()
        for o in res.split(",")
        if o.strip() in category_vocab and o.strip() not in coco_categories
    ]
    return list(dict.fromkeys(objs))[:3]

# =========================================================
# 提示词构建
# =========================================================
def build_caption_prompt(coco_objects, additional_objects):
    if coco_objects:
        coco_text = "\n".join(f"- {o['category']} at {o['position']}" for o in coco_objects)
        count_text = ", ".join(
            f"{k}: {v}" for k, v in Counter(o["category"] for o in coco_objects).items()
        )
    else:
        coco_text = "NONE"
        count_text = "NONE"

    additional_text = ", ".join(additional_objects) if additional_objects else "NONE"

    return f"""Describe this remote sensing image.
Objects: {coco_text}
Counts: {count_text}
Additional: {additional_text}

Write 3-5 complete, clear, detailed sentences.
Do not invent objects.
Only output the caption."""

def build_caption_without_coco_prompt(additional_objects):
    additional_text = ", ".join(additional_objects) if additional_objects else "NONE"
    return f"""Describe this remote sensing image.
Detected objects: {additional_text}

Write 3-5 complete, clear sentences.
Do not invent objects.
Only output the caption."""

# =========================================================
# 处理单张图片（线程内执行）
# =========================================================
def process_image(filename, img_info_all, img2ann, category_vocab):
    img_path = os.path.join(IMAGE_DIR, filename)
    if not os.path.exists(img_path):
        safe_print(f"[{filename}] ❌ File not found, skipping.")
        return {"image": filename, "caption": ""}

    safe_print(f"[{filename}] 🚀 Start processing...")

    b64img = image_to_base64(img_path)

    coco_objects = []
    if filename in img2ann:
        img_info = img_info_all[filename]
        W, H = img_info["width"], img_info["height"]
        for ann in img2ann[filename]:
            pos = get_position(*ann["bbox"], W, H)
            coco_objects.append({"category": ann["category"], "position": pos})

    safe_print(f"\n[{filename}] STEP: BUILD_COCO_CONTEXT")
    safe_print(f"{'─'*60}")
    if coco_objects:
        for o in coco_objects:
            safe_print(f"  - {o['category']} @ {o['position']}")
    else:
        safe_print("  (No COCO annotations found)")

    coco_cats = list({o["category"] for o in coco_objects})
    additional = detect_additional_objects(img_path, category_vocab, coco_cats, b64img, filename)

    safe_print(f"[{filename}] Additional objects detected: {additional}")

    if coco_objects:
        prompt = build_caption_prompt(coco_objects, additional)
        step_name = "CAPTION_WITH_COCO"
    else:
        prompt = build_caption_without_coco_prompt(additional)
        step_name = "CAPTION_WITHOUT_COCO"

    caption = generate(prompt, img_path, b64img, filename=filename, step=step_name)

    safe_print(f"[{filename}] ✅ Done. Caption: {caption[:80]}...\n")
    return {"image": filename, "caption": caption.strip()}

# =========================================================
# ★ 实时写入：每完成一条立刻原子写入，不等批次凑满 ★
# 原子替换（先写 .tmp 再 os.replace）保证即使程序中途崩溃
# 已写入的 JSON 文件也不会损坏
# =========================================================
def append_and_save(results, new_item, output_file):
    with results_lock:
        results.append(new_item)
        tmp_file = output_file + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        os.replace(tmp_file, output_file)

# =========================================================
# 主函数（多线程并发 + 断点续跑）
# =========================================================
def main():
    category_vocab = load_categories(CATEGORY_PATH)
    img_info_all, img2ann = load_coco(COCO_PATH)

    all_images = [
        f for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    print(f"✅ Total images: {len(all_images)}")

    results = []
    processed_files = set()

    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            results = json.load(f)
        processed_files = {item["image"] for item in results}
        print(f"✅ 已加载 {len(results)} 条历史记录，继续生成...")

    todo_images = [f for f in all_images if f not in processed_files]
    print(f"📋 待处理: {len(todo_images)} 张 | 并发数: {MAX_WORKERS}")

    if not todo_images:
        print("🎉 Nothing to do, all images already processed!")
        return

    total = len(todo_images)
    completed_count = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_fname = {
            executor.submit(process_image, fname, img_info_all, img2ann, category_vocab): fname
            for fname in todo_images
        }

        for future in as_completed(future_to_fname):
            fname = future_to_fname[future]
            try:
                res = future.result()
            except Exception as e:
                safe_print(f"[{fname}] ❌ Exception: {e}")
                res = {"image": fname, "caption": ""}

            # ★ 每完成一条立刻写入，无需等待批次 ★
            append_and_save(results, res, OUTPUT_FILE)
            completed_count += 1
            safe_print(f"💾 [{completed_count}/{total}] 已写入 → {fname}")

    print(f"\n🎉 All done! Total: {len(results)} results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()