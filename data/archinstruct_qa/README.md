# ArchInstruct-QA annotations

We provide Chinese-language annotations linked to PDF and webpage evidence. Use `rag_dataset.json` as the batch evaluation input for the prepared PDF collection. Its `qa_count` and `category_counts` describe the records in that file. In each category file, `qa_count` gives the benchmark category size and `release_qa_count` gives the number of entries in `examples`. Each record has a stable `uid`, a question, a reference answer, and one primary evidence page. See the [annotation license](LICENSE.md).

Category 08 records housing and real-estate information from captured webpages. The source page label and `source_excerpt` identify the page and section of the captured material. Prices, dates, and availability reflect the captures used to annotate the questions. [Category 08 annotations](08_housing_price_real_estate_market.json)

In each PDF-backed category file, `pdf_bibliography` maps each PDF basename to a short edition description. Each description begins with its bibliography identifier from Supplementary Material Section E and uses the title, publication details, and any available ISBN or standard designation to identify the edition. Use the basename for file matching. `record_source_map.json` joins the main annotations by `uid` and records the expected PDF checksum, page count, and physical evidence page. `meta_info.reference_page` retains the original annotation label. Use `meta_info.pdf_physical_page` to locate the evidence and score retrieval or citations. This position counts from the start of the mapped PDF, including any front matter. Questions about building standards are evaluated against the mapped editions. Consult the applicable standards for practice.

## Verify source files

Run the PDF annotation and source-map check and the category 08 annotation check from the repository root.

```bash
python -m scripts.validate_dataset --profile bundled --dataset data/archinstruct_qa/rag_dataset.json --source-map data/archinstruct_qa/record_source_map.json
python -m scripts.validate_dataset --dataset data/archinstruct_qa/08_housing_price_real_estate_market.json
```

Use the bibliography and links below to locate the editions. Place the source PDFs in `data/archinstruct_qa/pdf/` using the `pdf_file` basenames listed in `record_source_map.json`, then run the verification command below.

| Edition | Source |
|---|---|
| 建筑物理 (5th edition, ISBN 978-7-112-25665-5) | [Library catalog](https://jp.tfswufe.edu.cn/opac/book/19e60bebd802b02703e39e0d4a3db639) |
| 中国古典园林分析 (1986) | [National Diet Library](https://ndlsearch.ndl.go.jp/books/R100000002-Ia0000030211) |
| GB 50352-2019 | [Ministry announcement and PDF attachment](https://www.mohurd.gov.cn/gongkai/zc/wjk/art/2024/art_17339_240715.html) · [Sanming housing authority mirror](https://zjj.sm.gov.cn/xxgk/fgwj/jsbz/202011/t20201117_1591287.htm) |
| GB 50763-2012 | [China Architecture & Building Press](https://ebook.chinabuilding.com.cn/zbooklib/book/detail/show?SiteID=1&bookID=58442) |
| GB 55031-2022 | [Ministry announcement and PDF attachment](https://www.mohurd.gov.cn/gongkai/zc/wjk/art/2022/art_17339_767703.html) |
| GB 55037-2022 | [Ministry announcement and PDF attachment](https://www.mohurd.gov.cn/gongkai/zc/wjk/art/2024/art_17339_770016.html) |
| JGJ 39-2016 (2019 edition) | [China Architecture & Building Press](https://ebook.chinabuilding.com.cn/zbooklib/book/detail/show?SiteID=1&bookID=114932) |

```bash
python -m scripts.verify_evidence_pages --dataset data/archinstruct_qa/rag_dataset.json --source-map data/archinstruct_qa/record_source_map.json --pdf-dir data/archinstruct_qa/pdf --output pdf_verification.json
```

For a smaller collection, give `--dataset` a PDF query file containing only records backed by the PDFs you prepared. Keep their UIDs and page metadata and use the same source map.

Then render the PDFs, keep the render manifests, extract text, and build the two indexes. Use the same repository revision for annotations and mappings. Record the exact source files included in the retrieval corpus, since adding or removing files changes the ranking. See the [setup guide](../../README.md).
