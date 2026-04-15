from icrawler.builtin import BingImageCrawler

classes = {
    "bicicleta": "bicicleta calle",
    "gafas": "gafas de sol persona",
    "guitarra": "guitarra instrumento",
    "mochila": "mochila escolar",
    "paraguas": "paraguas lluvia",
    "reloj": "reloj de pulsera",
    "silla": "silla moderna",
    "taza": "taza café",
    "teclado": "teclado ordenador",
    "zapato": "zapatos deportivos"
}

for cls, keyword in classes.items():
    print(f"\nDescargando imágenes de: {cls}...")

    crawler = BingImageCrawler(storage={'root_dir': f'data_raw/{cls}'})

    crawler.crawl(
        keyword=f"{keyword} foto real",
        max_num=200
    )

print("\n✅ Descarga completada")