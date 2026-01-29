from ingestion import ingest_data
from transformation import clean_data
from app import build_app

def main():
    df_raw = ingest_data()
    clean_data(df_raw)

    app = build_app()
    app.launch()

if __name__ == "__main__":
    main()
