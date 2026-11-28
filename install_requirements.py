import subprocess
import sys

# 'punkt_tab' is needed by NLTK >= 3.9 (older versions simply don't have it)
NLTK_DATA = ['punkt', 'punkt_tab', 'wordnet', 'omw-1.4', 'stopwords']


def install_requirements():
    """Install required packages using pip, then download the NLTK data."""
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        
        # Install NLTK data
        import nltk
        for resource in NLTK_DATA:
            nltk.download(resource)
        
        print("Successfully installed all requirements.")
    except Exception as e:
        print(f"Error installing requirements: {e}")

if __name__ == "__main__":
    install_requirements()
