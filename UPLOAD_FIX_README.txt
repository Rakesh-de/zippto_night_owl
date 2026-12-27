ZIPPT0 NIGHT OWL - STREAMLIT DEPLOYMENT FIX

Why the app showed "Processed data not found":
The dashboard expects data/processed/since_launch_delivered_orders.csv, but this
44.4 MB CSV is larger than GitHub's 25 MB browser-upload limit and was not
uploaded. This patch includes the same processed data gzip-compressed to about
8.2 MB and updates app.py to load the .csv.gz file automatically when the plain
CSV is absent.

UPLOAD THESE FILES INTO THE EXISTING REPOSITORY ROOT, PRESERVING PATHS:
1) app.py                                      (replace existing file)
2) data/processed/since_launch_delivered_orders.csv.gz
3) data/processed/store_master.csv             (replace/add)
4) data/raw/cost_sheet.json                    (replace/add)

Do NOT upload the 44 MB uncompressed CSV. Keep requirements.txt at the root.
After committing, Streamlit Community Cloud should automatically reboot. If it
does not, open the Streamlit app menu and choose Reboot app.

The original uncompressed CSV is still included in the local analysis bundle;
the .gz copy contains the same rows and columns.
