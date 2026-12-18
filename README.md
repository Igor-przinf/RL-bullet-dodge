# Projekt RL: Sterowanie agentem w grze unikania pocisków

Projekt realizowany w ramach przedmiotu **Uczenie się ze wzmocnieniem** (WEiI PRz 2026/2027).

## Autor
* Igor Paśko (177137)

## Opis projektu
Celem projektu jest zaprojektowanie, zaimplementowanie i przetestowanie agenta sterowanego algorytmem uczenia ze wzmocnieniem (RL), którego zadaniem jest unikanie nadciągających pocisków i maksymalizacja czasu przeżycia na planszy 2D.

## Uruchomienie
~~~bash
git clone https://github.com/Igor-przinf/RL-bullet-dodge.git
cd RL-bullet-dodge
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train_baseline.py --episodes 100
python src/train_dqn.py --episodes 400 --seed 42
~~~

Trening DQN był uruchamiany na CPU w Google Colab z powodu lokalnej blokady DLL dla PyTorch na Windowsie. Wyniki i artefakty zapisywane są w katalogu `results/` (`baseline_results.json`, `dqn_policy.pt`, `dqn_results.json`, `dqn_learning_curve.png`).
