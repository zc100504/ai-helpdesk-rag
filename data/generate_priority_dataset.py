"""
Priority-specific dataset generator for
Desa Punggul ticket triage.

Generates 4000 rows balanced by priority:
  1000 darurat (emergency)
  1000 tinggi (high)
  1000 sedang (medium)
  1000 rendah (low/information)

Priority is the PRIMARY signal.
Category provides complaint context only.
"""

import os
import json
import time
import random
import requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_URL = (
    "https://generativelanguage.googleapis.com"
    "/v1beta/models/gemini-3.5-flash-lite"
    ":generateContent"
)

OUTPUT_PATH = Path("data/priority_training_data.csv")
BATCH_SIZE  = 20
TARGET_PER_PRIORITY = 1000

# All 9 consolidated categories as context
CATEGORIES = [
    {"category": "Infrastruktur dan Pemukiman Desa",
     "pic": "Kasi Pelayanan"},
    {"category": "Air Bersih dan Sanitasi",
     "pic": "Kasi Pelayanan"},
    {"category": "Energi dan Penerangan",
     "pic": "Kasi Pelayanan"},
    {"category": "Lingkungan Hidup",
     "pic": "Kasi Pelayanan"},
    {"category": "Kesehatan dan Kesejahteraan",
     "pic": "Kasi Kesejahteraan"},
    {"category": "Tata Kelola dan Keadilan",
     "pic": "Kasi Pemerintahan"},
    {"category": "Ekonomi dan Koperasi",
     "pic": "Sekretaris Desa"},
    {"category": "Pendidikan dan Pemberdayaan",
     "pic": "Sekretaris Desa"},
    {"category": "Kelembagaan Desa",
     "pic": "Sekretaris Desa"},
]

# Same 9 personas from generate_dataset.py
PERSONAS = [
    {
        "name": "Pak Wayan Suardika",
        "style": "sangat informal, kalimat pendek, "
                 "dialek Bali, pakai suksma/perbekel"
    },
    {
        "name": "Ni Kadek Sari",
        "style": "informal, singkatan (yg,tdk,lg), "
                 "menyebut dampak ke usaha"
    },
    {
        "name": "I Made Yoga Pratama",
        "style": "semi-formal, bahasa Indonesia baik, "
                 "detail dan panjang"
    },
    {
        "name": "Pak I Nyoman Gede Artana",
        "style": "formal terstruktur, Dengan hormat, "
                 "kalimat lengkap"
    },
    {
        "name": "Mang Ketut Rena",
        "style": "sangat singkat, kosakata sederhana, "
                 "matur suksma"
    },
    {
        "name": "Luh Putu Aningsih",
        "style": "profesional hangat, menyebut "
                 "dampak ke anak-anak/sekolah"
    },
    {
        "name": "James (wisatawan Australia)",
        "style": "bahasa Indonesia formal terjemahan, "
                 "kosakata: pasokan air, akomodasi"
    },
    {
        "name": "Yuki (wisatawan Jepang)",
        "style": "sangat sopan formal terjemahan, "
                 "nada meminta maaf"
    },
    {
        "name": "Elena (wisatawan Eropa)",
        "style": "terstruktur profesional terjemahan, "
                 "menyebut waktu spesifik"
    },
]

# Priority-specific prompts
# Priority is FRONT AND CENTRE in each prompt
PRIORITY_PROMPTS = {
    "darurat": """
Buat {n} keluhan DARURAT/EMERGENCY dari warga atau
tamu Desa Punggul, Badung, Bali.

PENTING: Ini adalah situasi DARURAT yang memerlukan
penanganan SEGERA. Situasi mengancam keselamatan jiwa,
kesehatan kritis, atau infrastruktur sangat berbahaya.

Konteks kategori: {category}
Petugas yang dituju: {pic}

WAJIB mengandung minimal satu dari:
segera, darurat, kritis, mendesak, bahaya, parah,
tidak bisa menunggu, sudah ada korban, mengancam jiwa,
berbahaya sekali, tolong cepat, butuh bantuan segera,
kondisi darurat, tidak aman, gawat darurat

Situasi yang HARUS digambarkan:
- Ancaman langsung terhadap keselamatan manusia
- Kondisi kesehatan yang mengancam jiwa
- Infrastruktur yang sangat berbahaya dan sudah menelan korban
- Keadaan yang tidak bisa menunggu lebih dari beberapa jam

Gaya penulisan BERVARIASI menggunakan persona berbeda:
{persona_desc}

Format JSON array SAJA, tanpa teks lain:
[
  {{
    "text": "keluhan darurat di sini",
    "category": "{category}",
    "priority": "darurat",
    "pic": "{pic}"
  }}
]
""",

    "tinggi": """
Buat {n} keluhan PRIORITAS TINGGI dari warga atau
tamu Desa Punggul, Badung, Bali.

PENTING: Masalah SERIUS yang mempengaruhi banyak orang
atau fungsi penting desa. Perlu penanganan dalam 1-3 hari.
BUKAN darurat tapi TIDAK bisa diabaikan lama.

Konteks kategori: {category}
Petugas yang dituju: {pic}

WAJIB menggambarkan:
- Masalah yang sudah berlangsung lebih dari 3 hari
- Mempengaruhi banyak warga atau keluarga
- Mengganggu aktivitas penting (ke sekolah, bekerja,
  ibadah, upacara adat)
- Perlu penanganan segera tapi bukan darurat jiwa

Gunakan frasa: sudah lama, mengganggu banyak warga,
berdampak besar, perlu segera ditangani, sudah
beberapa hari, sangat mengganggu

Gaya penulisan BERVARIASI:
{persona_desc}

Format JSON array SAJA:
[
  {{
    "text": "keluhan tinggi di sini",
    "category": "{category}",
    "priority": "tinggi",
    "pic": "{pic}"
  }}
]
""",

    "sedang": """
Buat {n} keluhan PRIORITAS SEDANG dari warga atau
tamu Desa Punggul, Badung, Bali.

PENTING: Keluhan NORMAL yang perlu ditangani dalam
seminggu. Mempengaruhi individu atau kelompok kecil.
Tidak mengancam keselamatan. Masalah nyata tapi
tidak mendesak.

Konteks kategori: {category}
Petugas yang dituju: {pic}

Situasi tipikal:
- Keluhan individual tentang layanan
- Masalah yang mengganggu tapi tidak berbahaya
- Permintaan perbaikan non-mendesak
- Laporan kondisi yang perlu perhatian

Hindari kata-kata darurat atau sangat mendesak.
Gunakan gaya keluhan normal warga.

Gaya penulisan BERVARIASI:
{persona_desc}

Format JSON array SAJA:
[
  {{
    "text": "keluhan sedang di sini",
    "category": "{category}",
    "priority": "sedang",
    "pic": "{pic}"
  }}
]
""",

    "rendah": """
Buat {n} pertanyaan atau saran PRIORITAS RENDAH dari
warga atau tamu Desa Punggul, Badung, Bali.

PENTING: BUKAN keluhan mendesak. Harus berupa:
- Pertanyaan informasi: "ingin bertanya", "kapan jadwal",
  "mohon informasi", "mau tanya"
- Saran atau usulan: "saya sarankan", "ide untuk desa",
  "usulan program", "saran perbaikan"
- Permintaan non-urgent: "jika ada waktu", "tidak
  terburu-buru", "sekedar laporan", "untuk ke depannya"
- Apresiasi + saran ringan

Konteks kategori: {category}
Petugas yang dituju: {pic}

JANGAN tulis keluhan mendesak atau situasi berbahaya.
Ini harus terasa santai dan informatif, bukan urgent.

Gaya penulisan BERVARIASI:
{persona_desc}

Format JSON array SAJA:
[
  {{
    "text": "pertanyaan/saran di sini",
    "category": "{category}",
    "priority": "rendah",
    "pic": "{pic}"
  }}
]
"""
}

VALID_PRIORITIES = {'darurat','tinggi','sedang','rendah'}
VALID_CATEGORIES = {c['category'] for c in CATEGORIES}
VALID_PICS = {
    'Kasi Pelayanan','Kasi Kesejahteraan',
    'Kasi Pemerintahan','Sekretaris Desa'
}


def generate_priority_batch(
    priority: str,
    category: str,
    pic: str,
    n: int = BATCH_SIZE
) -> list[dict]:
    """Generate n rows for a specific priority level."""

    # Select 3 random personas for variety
    selected = random.sample(PERSONAS, min(3, len(PERSONAS)))
    persona_desc = "\n".join([
        f"- {p['name']}: {p['style']}"
        for p in selected
    ])

    prompt = PRIORITY_PROMPTS[priority].format(
        n=n,
        category=category,
        pic=pic,
        persona_desc=persona_desc
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.9,
            "maxOutputTokens": 4096,
        }
    }

    for attempt in range(3):
        try:
            r = requests.post(
                GEMINI_URL, headers={"x-goog-api-key": GEMINI_KEY},  # not in the URL (logs)
                json=payload, timeout=30)

            if r.status_code == 429:
                wait = 60 * (attempt + 1)
                print(f"    Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue

            if r.status_code != 200:
                print(f"    Error {r.status_code}")
                time.sleep(20)
                continue

            raw = r.json()['candidates'][0]['content']\
                ['parts'][0]['text'].strip()
            raw = raw.replace('```json','').replace('```','').strip()

            items = json.loads(raw)
            if not isinstance(items, list):
                items = [items]

            # Validate all fields
            valid = [
                item for item in items
                if item.get('priority') in VALID_PRIORITIES
                and item.get('category') in VALID_CATEGORIES
                and item.get('pic') in VALID_PICS
                and item.get('text', '').strip()
                and len(item.get('text','')) >= 15
                and item.get('priority') == priority
            ]

            # Remove unexpected keys
            valid = [
                {k: v for k, v in item.items()
                 if k in {'text','category','priority','pic'}}
                for item in valid
            ]

            return valid

        except Exception as e:
            print(f"    Exception: {e}")
            time.sleep(20)

    return []


def generate_priority_dataset():
    """Generate 4000-row priority-focused dataset."""

    # Load existing if any
    if OUTPUT_PATH.exists():
        existing = pd.read_csv(OUTPUT_PATH)
        print(f"Loaded existing: {len(existing)} rows")
    else:
        existing = pd.DataFrame(
            columns=['text','category','priority','pic'])
        print("Starting fresh priority dataset")

    priorities = ['darurat','tinggi','sedang','rendah']
    all_new_rows = []

    for priority in priorities:
        # Count existing rows for this priority
        existing_count = len(
            existing[existing['priority'] == priority])
        needed = TARGET_PER_PRIORITY - existing_count

        if needed <= 0:
            print(f"\n[{priority}] Already at target "
                  f"({existing_count} rows) — skipping")
            continue

        print(f"\n{'='*50}")
        print(f"Priority: {priority.upper()}")
        print(f"  Existing: {existing_count}")
        print(f"  Target:   {TARGET_PER_PRIORITY}")
        print(f"  Needed:   {needed}")
        print(f"{'='*50}")

        priority_rows = []
        # Distribute across all 9 categories
        rows_per_cat = needed // len(CATEGORIES)
        remainder   = needed % len(CATEGORIES)

        random.shuffle(CATEGORIES)

        for i, cat_info in enumerate(CATEGORIES):
            cat_target = rows_per_cat + (
                1 if i < remainder else 0)
            if cat_target <= 0:
                continue

            cat_rows = []
            while len(cat_rows) < cat_target:
                remaining = cat_target - len(cat_rows)
                batch_n   = min(BATCH_SIZE, remaining)

                batch = generate_priority_batch(
                    priority=priority,
                    category=cat_info['category'],
                    pic=cat_info['pic'],
                    n=batch_n
                )
                cat_rows.extend(batch)

                print(f"  [{cat_info['category'][:35]}] "
                      f"{len(cat_rows)}/{cat_target}")

                if len(batch) == 0:
                    time.sleep(30)

            priority_rows.extend(
                cat_rows[:cat_target])

        all_new_rows.extend(priority_rows)
        print(f"  ✓ {priority}: {len(priority_rows)} rows")

        # Save incrementally after each priority
        all_rows = pd.concat([
            existing,
            pd.DataFrame(all_new_rows)
        ], ignore_index=True)
        all_rows.to_csv(OUTPUT_PATH,
                        index=False, encoding='utf-8')
        print(f"  Saved {len(all_rows)} rows total")

    # Final dataset
    final = pd.read_csv(OUTPUT_PATH)
    print(f"\n{'='*50}")
    print(f"PRIORITY DATASET COMPLETE")
    print(f"Total rows: {len(final)}")
    print(f"Priority distribution:")
    print(final['priority'].value_counts())
    print(f"Category distribution:")
    print(final['category'].value_counts())
    print(f"Nulls: {final.isnull().sum().sum()}")
    print(f"Duplicates: {final.duplicated().sum()}")

    return final


if __name__ == "__main__":
    generate_priority_dataset()
