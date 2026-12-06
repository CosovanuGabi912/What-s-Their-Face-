# External dog photos (issue #20)

Photos from Wikimedia Commons, used only to check whether the breed classifiers look better on Stanford Dogs than on other photos (ImageNet leakage). They are never used for training, validation or choosing thresholds.

- **Breeds:** Siberian Husky, Alaskan Malamute, Golden Retriever, Beagle, Pug, Border Collie; 20 photos each, 120 in total, from 95 authors.
- **Why they cannot be in ImageNet:** every photo was taken in 2012 or later, and ImageNet was collected in 2009-2010. CLIP is different: it was trained on web photos, so it may have seen some of them.
- **Selection:** `scripts/download_external_photos.py` picks the files with fixed rules (see the top of the script). The candidates were then reviewed by eye on contact sheets; 42 of the 192 candidates were rejected (several dogs, no clear dog, a near-duplicate, clearly another breed, a child, or a person as the main subject). They are listed in `rejected.json` and replaced by the next candidate. Photos were not removed for being hard, and the breed is the one Commons gives.
- **Changes:** resized to at most 640 px on the longest side, re-encoded as JPEG, metadata removed.
- **Licences:** only CC0, public domain, CC BY and CC BY-SA. The author, licence and source page of every photo are in `manifest.json`; keep that file next to the photos, because the licences require attribution.
