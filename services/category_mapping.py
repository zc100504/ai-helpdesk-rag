# Consolidate 18 SDG categories → 9
# Based on semantic similarity and same PIC department

CATEGORY_MAPPING = {
    # Infrastruktur + Kawasan merged (same PIC)
    "Infrastruktur dan Inovasi Desa":
        "Infrastruktur dan Pemukiman Desa",
    "Kawasan Pemukiman Desa Aman dan Nyaman":
        "Infrastruktur dan Pemukiman Desa",

    # Unchanged single categories
    "Desa Layak Air Bersih dan Sanitasi":
        "Air Bersih dan Sanitasi",
    "Desa Berenergi Bersih dan Terbarukan":
        "Energi dan Penerangan",

    # Unchanged merged groups
    "Konsumsi dan Produksi Desa Sadar Lingkungan":
        "Lingkungan Hidup",
    "Desa Tanggap Pertumbuhan Iklim":
        "Lingkungan Hidup",
    "Desa Peduli Lingkungan Laut":
        "Lingkungan Hidup",
    "Desa Peduli Lingkungan Darat":
        "Lingkungan Hidup",

    "Desa Sehat dan Sejahtera":
        "Kesehatan dan Kesejahteraan",
    "Desa Tanpa Kemiskinan":
        "Kesehatan dan Kesejahteraan",
    "Desa Tanpa Kelaparan":
        "Kesehatan dan Kesejahteraan",

    "Desa Damai Berkeadilan":
        "Tata Kelola dan Keadilan",
    "Desa Tanpa Kesenjangan":
        "Tata Kelola dan Keadilan",

    "Pertumbuhan Ekonomi Desa Merata":
        "Ekonomi dan Koperasi",
    "Kemitraan untuk Pembangunan Desa":
        "Ekonomi dan Koperasi",

    "Pendidikan Desa Berkualitas":
        "Pendidikan dan Pemberdayaan",
    "Keterlibatan Perempuan Desa":
        "Pendidikan dan Pemberdayaan",

    "Kelembagaan Desa Dinamis dan Budaya Adaptif":
        "Kelembagaan Desa",
}

# Updated PIC mapping for consolidated categories
CONSOLIDATED_PIC_MAPPING = {
    "Infrastruktur dan Pemukiman Desa": "Kasi Pelayanan",
    "Air Bersih dan Sanitasi":          "Kasi Pelayanan",
    "Energi dan Penerangan":            "Kasi Pelayanan",
    "Lingkungan Hidup":                 "Kasi Pelayanan",
    "Kesehatan dan Kesejahteraan":      "Kasi Kesejahteraan",
    "Tata Kelola dan Keadilan":         "Kasi Pemerintahan",
    "Ekonomi dan Koperasi":             "Sekretaris Desa",
    "Pendidikan dan Pemberdayaan":      "Sekretaris Desa",
    "Kelembagaan Desa":                 "Sekretaris Desa",
}

def apply_mapping(df):
    """Apply category consolidation to dataframe."""
    import pandas as pd
    df = df.copy()
    df['category_original'] = df['category']
    df['category'] = df['category'].map(
        CATEGORY_MAPPING)
    unmapped = df['category'].isna().sum()
    if unmapped > 0:
        print(f"WARNING: {unmapped} rows "
              f"could not be mapped")

    # Drop rows that could not be mapped
    before = len(df)
    df = df.dropna(subset=['category'])
    dropped = before - len(df)
    if dropped > 0:
        print(f'Dropped {dropped} unmapped rows')

    return df
