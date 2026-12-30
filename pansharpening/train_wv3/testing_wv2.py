import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.testing import main
if __name__ == '__main__':
    main('WV3', test_sensor='WV2')
