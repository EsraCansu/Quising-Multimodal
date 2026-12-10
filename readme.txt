MALICIOUS ATTACHMENT DATASET (MULTI-FORMAT)
--------------------------------------------

This dataset provides a comprehensive collection of malicious and benign digital attachments across multiple file types, including Word documents, Excel spreadsheets, PDF files, HTML web pages, and QR codes. 

DATASET STRUCTURE
-----------------
The dataset is organized into five main folders. Each folder contains two ZIP files: one for benign samples and one for malicious samples.

Dataset/
 ├── Excel/
 │    ├── Benign_Excel.zip
 │    └── Malicious_Excel.zip
 ├── HTML/
 │    ├── Benign_HTML.zip
 │    └── Malicious_HTML.zip
 ├── PDF/
 │    ├── Benign_PDF.zip
 │    └── Malicious_PDF.zip
 ├── QR Codes/
 │    ├── Benign_QR.zip
 │    └── Malicious_QR.zip
 └── Word Document/
      ├── Benign_Word.zip
      └── Malicious_Word.zip

Each ZIP archive contains raw document samples in their original formats. 
FILE TYPE DESCRIPTION
---------------------
Word Document: Microsoft Word files with and without macros (.doc, .docx, .docm, .dotm)
Excel: Spreadsheet files including formula-based and macro-enabled types (.xls, .xlsx, .xlsm)
PDF: Portable Document Format files containing metadata, object streams, and embedded content (.pdf)
HTML: Webpage files collected from phishing and benign sources (.html, .htm)
QR Codes: Image-based dataset of QR codes generated from malicious and benign URLs (.png, .jpg)


DATA DESCRIPTION
----------------
Each dataset subset contains two balanced classes:

Benign: Legitimate files collected from trusted public and institutional repositories (government data portals, academic datasets, open data sources).
Malicious: Files obtained from verified malware and phishing feeds such as MalwareBazaar, PhishTank, and VirusShare. All samples were sanitized and verified for safe distribution.


INTENDED USE
------------
This dataset is provided for research and educational purposes only. It is intended for:
- Machine learning–based malicious attachment detection
- Feature extraction and document behavior analysis
- Cross-format phishing and malware research
- Structural, lexical, and visual feature evaluation
- Comparative study between file-based and image-based approaches


HOW TO USE
----------
1. Extract the ZIP archives
   Example:
   unzip Benign_Word.zip -d Word_Document/Benign/
   unzip Malicious_Word.zip -d Word_Document/Malicious/

   After extraction:
   Word Document/
     ├── Benign/
     │    ├── file_001.docx
     │    ├── file_002.docm
     └── Malicious/
          ├── file_001.docx
          ├── file_002.docm

2. Run feature extraction (optional)
   Use the provided Jupyter notebooks for feature extraction:
   - Doc_Feature_Extraction.ipynb
   - Excel_Feature_Extraction.ipynb
   - PDF_Feature_Extraction.ipynb
   - HTML_Feature_Extraction.ipynb

   Each notebook extracts between 30–50 structural and content-based features and outputs a CSV file for machine learning.

3. Example machine learning pipeline
   - Extract features using the notebooks
   - Label data (0 for benign, 1 for malicious)
   - Perform feature selection (SHAP or Random Forest)
   - Train models such as Random Forest, XGBoost, or Decision Tree
   - Evaluate performance using accuracy, precision, recall, and F1-score


DATASET STATISTICS
------------------
To be updated with actual numbers upon publication:
Word: --- benign / --- malicious
Excel: --- benign / --- malicious
PDF: --- benign / --- malicious
HTML: --- benign / --- malicious
QR Codes: --- benign / --- malicious


ETHICAL AND LEGAL NOTES
-----------------------
- All malicious samples are inert and cannot execute automatically.
- Use only in isolated or sandboxed environments.
- Redistribution or modification is allowed for academic and research purposes only.
- Commercial use is prohibited without written permission.


LICENSE
-------
This dataset is released under the Creative Commons Attribution–NonCommercial 4.0 (CC BY-NC 4.0) license.
You may use and adapt the dataset for non-commercial research with proper citation.


CITATION
--------
If you use this dataset or associated scripts, please cite:

Nejati, N. et al. 
"A Comprehensive Multi-Format Malicious Attachment Dataset for Email Threat Detection."
Canadian Institute for Cybersecurity (CIC), University of New Brunswick, 2025.

BibTeX:
@dataset{nejati2025_malicious_attachment_dataset,
  author       = {Fatemeh Nejati and collaborators},
  title        = {A Comprehensive Multi-Format Malicious Attachment Dataset},
  year         = {2025},
  institution  = {Canadian Institute for Cybersecurity, University of New Brunswick},
  publisher    = {...},
  doi          = {to_be_assigned}
}


CONTACT
-------
Fatemeh Nejati
Cybersecurity Researcher, Canadian Institute for Cybersecurity (CIC)
University of New Brunswick (UNB), Canada
Email: fatemeh.nejati@unb.ca


ACKNOWLEDGMENTS
---------------
This dataset was developed at the
Canadian Institute for Cybersecurity (CIC)
in collaboration with the University of New Brunswick (UNB).

Special thanks to all contributors involved in data collection, sanitization, and evaluation.


SUMMARY
--------
This dataset provides a comprehensive and diverse resource for analyzing and detecting malicious attachments. 
It unifies Word, Excel, PDF, HTML, and QR-based data under a consistent labeling and extraction framework, enabling reproducible research in phishing, email malware, and attachment-based threat detection.


--------------------------------------------
