"""
download_data.py
================
Step 1: Automated Document Ingestion
-------------------------------------
This script handles downloading foundational AI research papers from ArXiv
and saving them as PDFs into the local `data/` directory.

Design decisions:
  - Uses `requests` with streaming to handle large PDF files efficiently.
  - Skips already-downloaded files so re-runs are safe (idempotent).
  - Implements retry logic with exponential backoff for network resilience.
  - All configuration (URLs, paths, headers) is imported from config.py.

Usage:
    python download_data.py
"""

import os
import time
import requests

# Import all configuration from our centralized config file
import config


# ===========================================================================
# SECTION 1: Directory Setup
# ===========================================================================

def create_data_directory(data_dir: str = config.DATA_DIR) -> str:
    """
    Creates the data directory if it does not already exist.

    Args:
        data_dir (str): Path to the directory where PDFs will be stored.
                        Defaults to config.DATA_DIR.

    Returns:
        str: The absolute path to the created (or existing) directory.
    """
    # os.makedirs with exist_ok=True is safe — won't raise an error if already exists
    os.makedirs(data_dir, exist_ok=True)
    print(f"[✓] Data directory ready: {data_dir}")
    return data_dir


# ===========================================================================
# SECTION 2: Single Paper Downloader
# ===========================================================================

def download_paper(
    name: str,
    url: str,
    dest_dir: str = config.DATA_DIR,
    max_retries: int = 3,
    backoff_factor: float = 2.0,
) -> str | None:
    """
    Downloads a single research paper PDF from a URL and saves it to disk.

    Implements:
      - Streaming download to avoid loading the full file into memory.
      - Skip logic: if the file already exists, download is skipped.
      - Retry logic with exponential backoff for transient network errors.

    Args:
        name         (str):   Logical name of the paper (used as filename base).
        url          (str):   Direct download URL for the PDF.
        dest_dir     (str):   Destination directory. Defaults to config.DATA_DIR.
        max_retries  (int):   Number of retry attempts on failure.
        backoff_factor (float): Multiplier for wait time between retries.

    Returns:
        str | None: Full path to saved PDF if successful, None on failure.
    """
    # Construct the destination file path
    filename = f"{name}.pdf"
    filepath = os.path.join(dest_dir, filename)

    # ---- Skip if already downloaded ----
    if os.path.exists(filepath):
        size_kb = os.path.getsize(filepath) / 1024
        print(f"  [SKIP] '{filename}' already exists ({size_kb:.1f} KB)")
        return filepath

    print(f"  [↓]   Downloading '{filename}' from {url}")

    # ---- Retry loop ----
    for attempt in range(1, max_retries + 1):
        try:
            # Use a session for better performance and connection reuse
            with requests.Session() as session:
                # stream=True means the response body is not immediately downloaded
                response = session.get(
                    url,
                    headers=config.DOWNLOAD_HEADERS,
                    timeout=config.DOWNLOAD_TIMEOUT,
                    stream=True,
                    allow_redirects=True,  # ArXiv often redirects
                )

                # Raise an HTTPError for bad status codes (4xx, 5xx)
                response.raise_for_status()

                # Check Content-Type to ensure we got a PDF (not an error page)
                content_type = response.headers.get("Content-Type", "")
                if "pdf" not in content_type.lower() and "octet-stream" not in content_type.lower():
                    print(f"    [WARN] Unexpected Content-Type: {content_type}. Proceeding anyway.")

                # Write the file in binary chunks to handle large PDF files
                total_bytes = 0
                with open(filepath, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:  # Filter out keep-alive empty chunks
                            f.write(chunk)
                            total_bytes += len(chunk)

                size_kb = total_bytes / 1024
                print(f"  [✓]   Saved '{filename}' ({size_kb:.1f} KB)")
                return filepath

        except requests.exceptions.RequestException as e:
            print(f"    [ERROR] Attempt {attempt}/{max_retries} failed: {e}")
            if attempt < max_retries:
                wait_time = backoff_factor ** attempt
                print(f"    [WAIT] Retrying in {wait_time:.0f} seconds...")
                time.sleep(wait_time)
            else:
                print(f"    [FAIL] Could not download '{filename}' after {max_retries} attempts.")
                # Remove any partial file that may have been written
                if os.path.exists(filepath):
                    os.remove(filepath)
                return None


# ===========================================================================
# SECTION 3: Bulk Downloader (Orchestrates all papers)
# ===========================================================================

def download_all_papers(
    papers: dict = config.PAPERS,
    dest_dir: str = config.DATA_DIR,
) -> dict[str, str | None]:
    """
    Downloads all research papers defined in the config.

    Iterates over the `papers` dictionary and calls `download_paper` for each.
    Returns a summary dict mapping paper name → file path (or None if failed).

    Args:
        papers   (dict):  Dict of {name: url} pairs. Defaults to config.PAPERS.
        dest_dir (str):   Directory to save PDFs. Defaults to config.DATA_DIR.

    Returns:
        dict[str, str | None]: Mapping of paper name → saved filepath or None.
    """
    print("\n" + "=" * 60)
    print("  STEP 1: DOWNLOADING RESEARCH PAPERS")
    print("=" * 60)

    # Ensure the target directory exists before any downloads
    create_data_directory(dest_dir)

    results = {}
    total = len(papers)

    for idx, (name, url) in enumerate(papers.items(), start=1):
        print(f"\n  [{idx}/{total}] Paper: {name}")
        filepath = download_paper(name=name, url=url, dest_dir=dest_dir)
        results[name] = filepath

    # ---- Print Summary ----
    print("\n" + "-" * 60)
    print("  DOWNLOAD SUMMARY:")
    successful = [name for name, path in results.items() if path is not None]
    failed     = [name for name, path in results.items() if path is None]

    print(f"  ✓ Successful : {len(successful)}/{total}")
    if successful:
        for name in successful:
            print(f"      → {name}.pdf")

    if failed:
        print(f"  ✗ Failed     : {len(failed)}/{total}")
        for name in failed:
            print(f"      → {name}.pdf")

    print("=" * 60 + "\n")
    return results


# ===========================================================================
# SECTION 4: Script Entry Point
# ===========================================================================

if __name__ == "__main__":
    """
    Run this script directly to download all papers:
        python download_data.py
    """
    results = download_all_papers()

    # Exit with a non-zero code if any downloads failed (useful for CI/CD pipelines)
    failed_count = sum(1 for path in results.values() if path is None)
    if failed_count > 0:
        print(f"[WARNING] {failed_count} paper(s) failed to download. Check your internet connection.")
        exit(1)
    else:
        print("[✓] All papers downloaded successfully!")
        exit(0)
