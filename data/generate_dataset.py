import os
import sys
import json
import time
import pandas as pd
import requests
from pathlib import Path
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

load_dotenv()

GEMINI_KEY = os.getenv('GEMINI_API_KEY')
GEMINI_URL = (
    "https://generativelanguage.googleapis.com"
    "/v1beta/models/gemini-3.5-flash-lite"
    ":generateContent?key=" + GEMINI_KEY
)

# ── Category config ──────────────────────
CATEGORIES = [
    # Single consolidated → 1000 each
    {
        "category": "Infrastruktur dan Inovasi Desa",
        "pic": "Kasi Pelayanan",
        "target": 1000,
        "priorities": {"darurat":80,"tinggi":220,
                       "sedang":400,"rendah":300}
    },
    {
        "category": "Desa Layak Air Bersih dan Sanitasi",
        "pic": "Kasi Pelayanan",
        "target": 1000,
        "priorities": {"darurat":75,"tinggi":210,
                       "sedang":415,"rendah":300}
    },
    {
        "category": "Desa Berenergi Bersih dan Terbarukan",
        "pic": "Kasi Pelayanan",
        "target": 1000,
        "priorities": {"darurat":50,"tinggi":200,
                       "sedang":425,"rendah":325}
    },
    {
        "category": "Kawasan Pemukiman Desa Aman dan Nyaman",
        "pic": "Kasi Pelayanan",
        "target": 1000,
        "priorities": {"darurat":70,"tinggi":210,
                       "sedang":415,"rendah":305}
    },
    {
        "category": "Kelembagaan Desa Dinamis dan Budaya Adaptif",
        "pic": "Sekretaris Desa",
        "target": 1000,
        "priorities": {"darurat":30,"tinggi":170,
                       "sedang":450,"rendah":350}
    },

    # Lingkungan Hidup (4 merged) → 250 each = 1000
    {
        "category": "Konsumsi dan Produksi Desa Sadar Lingkungan",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {"darurat":15,"tinggi":50,
                       "sedang":110,"rendah":75}
    },
    {
        "category": "Desa Tanggap Pertumbuhan Iklim",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {"darurat":15,"tinggi":50,
                       "sedang":110,"rendah":75}
    },
    {
        "category": "Desa Peduli Lingkungan Laut",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {"darurat":10,"tinggi":45,
                       "sedang":115,"rendah":80}
    },
    {
        "category": "Desa Peduli Lingkungan Darat",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {"darurat":10,"tinggi":45,
                       "sedang":115,"rendah":80}
    },

    # Kesehatan (3 merged) → 333/334 each = 1000
    {
        "category": "Desa Sehat dan Sejahtera",
        "pic": "Kasi Kesejahteraan",
        "target": 333,
        "priorities": {"darurat":20,"tinggi":66,
                       "sedang":147,"rendah":100}
    },
    {
        "category": "Desa Tanpa Kemiskinan",
        "pic": "Kasi Kesejahteraan",
        "target": 333,
        "priorities": {"darurat":20,"tinggi":66,
                       "sedang":147,"rendah":100}
    },
    {
        "category": "Desa Tanpa Kelaparan",
        "pic": "Kasi Kesejahteraan",
        "target": 334,
        "priorities": {"darurat":20,"tinggi":67,
                       "sedang":147,"rendah":100}
    },

    # Tata Kelola (2 merged) → 500 each = 1000
    {
        "category": "Desa Damai Berkeadilan",
        "pic": "Kasi Pemerintahan",
        "target": 500,
        "priorities": {"darurat":25,"tinggi":100,
                       "sedang":220,"rendah":155}
    },
    {
        "category": "Desa Tanpa Kesenjangan",
        "pic": "Kasi Pemerintahan",
        "target": 500,
        "priorities": {"darurat":20,"tinggi":95,
                       "sedang":225,"rendah":160}
    },

    # Ekonomi (2 merged) → 500 each = 1000
    {
        "category": "Pertumbuhan Ekonomi Desa Merata",
        "pic": "Sekretaris Desa",
        "target": 500,
        "priorities": {"darurat":20,"tinggi":95,
                       "sedang":225,"rendah":160}
    },
    {
        "category": "Kemitraan untuk Pembangunan Desa",
        "pic": "Sekretaris Desa",
        "target": 500,
        "priorities": {"darurat":20,"tinggi":95,
                       "sedang":225,"rendah":160}
    },

    # Pendidikan (2 merged) → 500 each = 1000
    {
        "category": "Pendidikan Desa Berkualitas",
        "pic": "Sekretaris Desa",
        "target": 500,
        "priorities": {"darurat":25,"tinggi":97,
                       "sedang":220,"rendah":158}
    },
    {
        "category": "Keterlibatan Perempuan Desa",
        "pic": "Sekretaris Desa",
        "target": 500,
        "priorities": {"darurat":15,"tinggi":90,
                       "sedang":230,"rendah":165}
    },
]
# Original total: 9167 rows
# After apply_mapping: ~1000 per consolidated category

VALID_CATEGORIES = {cat['category']
                    for cat in CATEGORIES}

# Real Desa Punggul context
LOCATIONS = [
    "Banjar Kelodan", "Banjar Tengah", "Banjar Kaja",
    "Banjar Kelod", "Jalan Raya Punggul",
    "Jalan Raya Abiansemal", "Gang Nyoman",
    "Gang Ketut", "Punggul", "Sempidi",
    "Blahkiuh", "Darmasaba", "Bongkasa",
    "Mengwi", "Sangeh", "Sibangkaja"
]

REAL_SUGGESTIONS = [
    "ruang pertemuan kurang memadahi",
    "kawasan tanpa rokok di kantor perbekel",
    "koordinasi dengan pustu dan puskesmas",
    "inovasi layanan berbasis digital",
    "pembinaan BUMDesa lebih ditingkatkan",
    "posisi absen perlu ditinjau",
    "layanan lebih cepat dan responsif",
]


def call_gemini(prompt: str,
                retries: int = 3) -> str:
    """Call Gemini API with retry on 429."""
    for attempt in range(retries):
        try:
            resp = requests.post(
                GEMINI_URL,
                json={
                    "contents": [{
                        "parts": [{"text": prompt}]
                    }],
                    "generationConfig": {
                        "temperature": 0.9,
                        "maxOutputTokens": 4000,
                    }
                },
                timeout=30
            )
            if resp.status_code == 200:
                return (resp.json()
                    ['candidates'][0]
                    ['content']['parts'][0]['text']
                    .strip())
            elif resp.status_code == 429:
                wait = (attempt + 1) * 20
                print(f"    Rate limited, "
                      f"waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"    Error {resp.status_code}")
                time.sleep(5)
        except Exception as e:
            print(f"    Exception: {e}")
            time.sleep(5)
    return ""


def generate_batch(
    category: str,
    pic: str,
    priorities: dict,
    batch_size: int = 20
) -> list[dict]:
    """Generate one batch of tickets via Gemini."""

    # Build priority instruction
    priority_list = []
    for p, count in priorities.items():
        if count > 0:
            priority_list.append(
                f"{count} dengan prioritas {p}")
    priority_str = ", ".join(priority_list)

    prompt = f"""Kamu adalah generator data
pelatihan untuk sistem helpdesk Desa Punggul,
Badung, Bali, Indonesia.

Hasilkan tepat {batch_size} tiket pengaduan
warga yang realistis dalam Bahasa Indonesia.

Kategori: {category}
PIC yang bertanggung jawab: {pic}
Distribusi prioritas yang harus diikuti:
{priority_str}

Lokasi nyata yang bisa digunakan:
{', '.join(LOCATIONS)}

Referensi gaya penulisan nyata dari warga
Desa Punggul:
{chr(10).join('- ' + s for s in REAL_SUGGESTIONS)}

Aturan penting:
1. Semua teks dalam Bahasa Indonesia
2. Variasikan gaya penulisan:
   - Formal: "Dengan hormat, saya warga..."
   - Semi-formal: "Selamat pagi, mohon bantuan..."
   - Informal: "Pak/Bu, mau lapor nih..."
   - Sangat informal/dialek: "Tolong dong..."
3. Gunakan lokasi nyata di atas
4. Minimum 15 kata, maksimum 60 kata per tiket
5. Setiap tiket harus unik dan berbeda
6. Sesuaikan isi dengan kategori dan prioritas:
   - darurat: ancaman keselamatan mendesak
   - tinggi: masalah serius dampak besar
   - sedang: masalah normal perlu ditangani
   - rendah: saran atau pertanyaan informasi
7. Sertakan detail spesifik: lokasi, durasi,
   dampak, nama banjar/jalan

Kembalikan HANYA array JSON tanpa penjelasan:
[
  {{
    "text": "teks pengaduan di sini",
    "category": "{category}",
    "priority": "tinggi",
    "pic": "{pic}"
  }}
]

Pastikan total ada tepat {batch_size} objek
dalam array dan distribusi prioritas sesuai.
"""

    raw = call_gemini(prompt)
    if not raw:
        return []

    # Parse JSON — handle markdown code blocks
    raw = raw.strip()
    if raw.startswith('```'):
        lines = raw.split('\n')
        raw = '\n'.join(lines[1:-1])

    try:
        data = json.loads(raw)
        if isinstance(data, list):
            # Validate each row
            valid = []
            for item in data:
                if (isinstance(item, dict) and
                    'text' in item and
                    'category' in item and
                    'priority' in item and
                    'pic' in item and
                    len(item['text'].split()) >= 10):
                    valid.append(item)

            # Reject rows with invalid category names
            valid = [
                item for item in valid
                if item.get('category') in VALID_CATEGORIES
            ]

            # Remove unexpected keys
            valid = [
                {k: v for k, v in item.items()
                 if k in {'text', 'category', 'priority', 'pic'}}
                for item in valid
            ]
            return valid
    except json.JSONDecodeError as e:
        print(f"    JSON parse error: {e}")
        print(f"    Raw: {raw[:200]}")

    return []


def scale_priorities(priorities: dict, needed: int) -> dict:
    """Proportionally scale a priority distribution to sum to `needed`."""
    original_total = sum(priorities.values())
    if needed <= 0 or original_total == 0:
        return {p: 0 for p in priorities}

    raw = {p: needed * v / original_total
           for p, v in priorities.items()}
    scaled = {p: int(raw[p]) for p in raw}
    remainder = needed - sum(scaled.values())

    # Give leftover rows to the priorities with the largest fractional part
    fracs = sorted(
        raw.items(),
        key=lambda x: x[1] - int(x[1]),
        reverse=True
    )
    i = 0
    while remainder > 0:
        p = fracs[i % len(fracs)][0]
        scaled[p] += 1
        remainder -= 1
        i += 1

    return scaled


def generate_category_rows(
    category: str,
    pic: str,
    target: int,
    priorities: dict
) -> list[dict]:
    """Generate `target` rows for one category, honoring the priority mix."""
    cat_rows = []
    batch_size = 20
    attempts = 0
    max_attempts = (target // batch_size + 3) * 2

    while (len(cat_rows) < target and
           attempts < max_attempts):
        remaining = target - len(cat_rows)
        current_batch = min(
            batch_size, remaining + 5)

        # Adjust priorities for remaining rows
        current_priorities = {}
        generated_by_priority = {}
        for p in priorities:
            generated_by_priority[p] = sum(
                1 for r in cat_rows
                if r.get('priority') == p)

        for p, total_needed in priorities.items():
            already = generated_by_priority.get(
                p, 0)
            still_needed = max(
                0, total_needed - already)
            current_priorities[p] = still_needed

        batch = generate_batch(
            category, pic,
            current_priorities,
            current_batch
        )

        if batch:
            cat_rows.extend(batch)
            print(f"  Generated {len(cat_rows)}"
                  f"/{target} rows...")
        else:
            print(f"  Batch failed, retrying...")

        attempts += 1
        time.sleep(5)  # Rate limit buffer

    # Trim to exact target
    return cat_rows[:target]


def generate_all() -> pd.DataFrame:
    """Generate all rows from scratch."""
    all_rows = []
    total_target = sum(
        c['target'] for c in CATEGORIES)

    print(f"Generating {total_target} rows "
          f"across {len(CATEGORIES)} categories")
    print("=" * 50)

    for cat_config in CATEGORIES:
        category = cat_config['category']
        pic = cat_config['pic']
        target = cat_config['target']
        priorities = cat_config['priorities']

        print(f"\n[{category}]")
        print(f"  Target: {target} rows")

        cat_rows = generate_category_rows(
            category, pic, target, priorities)
        all_rows.extend(cat_rows)
        print(f"  ✓ Completed: {len(cat_rows)} rows")

    return pd.DataFrame(all_rows)


def generate_incremental(existing_df: pd.DataFrame) -> pd.DataFrame:
    """Top up each category to its configured target, generating only
    the additional rows needed. Returns just the new rows (not the
    existing ones)."""
    new_rows = []
    total_needed = 0

    print("Topping up existing dataset to new targets")
    print("=" * 50)

    for cat_config in CATEGORIES:
        category = cat_config['category']
        pic = cat_config['pic']
        target = cat_config['target']
        priorities = cat_config['priorities']

        existing_count = int(
            (existing_df['category'] == category).sum())
        needed = target - existing_count

        print(f"\n[{category}]")
        print(f"  Existing: {existing_count}, "
              f"Target: {target}, Needed: {max(0, needed)}")

        if needed <= 0:
            print(f"  ✓ Already at target, skipping")
            continue

        total_needed += needed
        needed_priorities = scale_priorities(priorities, needed)
        cat_rows = generate_category_rows(
            category, pic, needed, needed_priorities)
        new_rows.extend(cat_rows)
        print(f"  ✓ Completed: {len(cat_rows)} new rows")

    print(f"\nTotal new rows generated: {len(new_rows)} "
          f"(needed: {total_needed})")

    return pd.DataFrame(new_rows)


def verify_dataset(df: pd.DataFrame):
    """Print verification stats."""
    print("\n" + "=" * 50)
    print("DATASET VERIFICATION")
    print("=" * 50)
    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Null values: {df.isnull().sum().to_dict()}")
    print()
    print("Category distribution:")
    print(df['category'].value_counts().to_string())
    print()
    print("Priority distribution:")
    print(df['priority'].value_counts().to_string())
    print()
    print("PIC distribution:")
    print(df['pic'].value_counts().to_string())
    print()
    print("Sample rows:")
    for i, row in df.sample(5).iterrows():
        print(f"\n  Category: {row['category']}")
        print(f"  Priority: {row['priority']}")
        print(f"  PIC: {row['pic']}")
        print(f"  Text: {row['text'][:100]}...")


if __name__ == "__main__":
    # Create output directory
    Path("data").mkdir(exist_ok=True)
    output_path = Path("data/training_data.csv")

    print("Desa Punggul ML Training Data Generator")
    print("Using Gemini API for natural language")
    print("=" * 50)

    if output_path.exists():
        # Existing dataset found — top up to new targets and append
        existing_df = pd.read_csv(output_path)
        print(f"Loaded existing dataset: "
              f"{len(existing_df)} rows")

        new_df = generate_incremental(existing_df)
        df = pd.concat(
            [existing_df, new_df], ignore_index=True)
    else:
        # No existing dataset — generate everything from scratch
        df = generate_all()

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=['text'])
    after = len(df)
    if before != after:
        print(f"\nRemoved {before-after} duplicates")

    # Save
    df.to_csv(output_path, index=False,
              encoding='utf-8')
    print(f"\n✓ Saved to {output_path}")

    # Verify
    verify_dataset(df)
