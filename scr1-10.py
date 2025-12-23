import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import Counter, defaultdict
import warnings
import os
import json
import traceback
from pathlib import Path
import math
import calendar
import random
import subprocess
import sys
from quant_excel_loader import load_results_excel
from quant_data_core import compute_learning_signals, apply_learning_to_dataframe

# TensorFlow suppression
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# ML Libraries
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Deep Learning
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
tf.autograph.set_verbosity(0)
import logging
tf_logger = tf.get_logger()
tf_logger.setLevel(logging.ERROR)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings('ignore')

class UltimateAllPredictor:
    def __init__(self):
        self.slot_names = {1: "FRBD", 2: "GZBD", 3: "GALI", 4: "DSWR"}
        self.slot_name_to_id = {name: sid for sid, name in self.slot_names.items()}
        
        self.PROJECT_DIR = Path(__file__).resolve().parent
        self.COMBINED_DIR = self.PROJECT_DIR / "predictions" / "ultimate_all"
        self.COMBINED_DIR.mkdir(parents=True, exist_ok=True)
        
        # Path for weight storage
        self.WEIGHTS_FILE = self.PROJECT_DIR / "model_weights.json"
        self.PNL_FILE = self.PROJECT_DIR / "pnl.xlsx"
        
        # PNL calculation parameters
        self.stake_per_number = 10
        self.numbers_played = 25
        
        # Initialize with empty patterns
        self.initialize_pattern_packs()
        
        # Initialize model weights
        self.model_weights = {}
        self.processed_dates = set()
        self.script_performance_history = defaultdict(list)  # NEW: Track performance
        self.load_weights_from_json()
        
        # LSTM cache
        self.lstm_models = {}
        
        # Performance tracking
        self.performance_history = defaultdict(list)
        
        # Slot classification
        self.slot_classification = {"FRBD": "neutral", "GZBD": "neutral", "GALI": "neutral", "DSWR": "neutral"}
        self.slot_roi = {"FRBD": 0.0, "GZBD": 0.0, "GALI": 0.0, "DSWR": 0.0}
        
        # Feature Manager for auto-off mechanism
        self.feature_manager = FeatureManager()
    
    def initialize_pattern_packs(self):
        """Initialize dynamic pattern packs"""
        self.S40_numbers = {
            0,6,7,9,15,16,18,19,24,25,27,28,33,34,36,37,
            42,43,45,46,51,52,54,55,60,61,63,64,70,72,73,
            79,81,82,88,89,90,91,97,98
        }
        
        self.SLOT_HOT = {"FRBD": [], "GZBD": [], "GALI": [], "DSWR": []}
        self.SLOT_COLD = {"FRBD": [], "GZBD": [], "GALI": [], "DSWR": []}
        self.DIGIT_BIAS = {
            "FRBD": {"tens": [], "ones": [], "sums": []},
            "GZBD": {"tens": [], "ones": [], "sums": []},
            "GALI": {"tens": [], "ones": [], "sums": []},
            "DSWR": {"tens": [], "ones": [], "sums": []}
        }
        self.GLOBAL_MULTI_SLOT_HOT = []
        
        # Pattern sets
        self.pattern_3digit = self._generate_pattern_sets(3)
        self.pattern_4digit = self._generate_pattern_sets(4)
        self.pattern_6digit = self._generate_pattern_sets(6)
    
    def _generate_pattern_sets(self, length):
        """Generate pattern sets for given digit length"""
        patterns = {}
        for start in range(10):
            digits = [(start + i) % 10 for i in range(length)]
            pattern_name = ''.join(map(str, digits))
            pattern_set = set()
            for tens in digits:
                for ones in digits:
                    num = tens * 10 + ones
                    if 0 <= num <= 99:
                        pattern_set.add(num)
            patterns[pattern_name] = pattern_set
        return patterns
    
    def load_weights_from_json(self):
        """Load model weights from JSON file"""
        if self.WEIGHTS_FILE.exists():
            try:
                with open(self.WEIGHTS_FILE, 'r') as f:
                    data = json.load(f)
                self.model_weights = data.get('weights', {})
                self.processed_dates = set(data.get('processed_dates', []))
                self.script_performance_history = data.get('performance_history', defaultdict(list))
                print(f"✓ Loaded weights from {self.WEIGHTS_FILE}")
            except Exception as e:
                print(f"Error loading weights: {e}")
                self.initialize_default_weights()
        else:
            print("Weights file not found, initializing defaults")
            self.initialize_default_weights()
    
    def save_weights_to_json(self):
        """Save model weights to JSON file"""
        try:
            data = {
                'version': '1.1',
                'weights': self.model_weights,
                'processed_dates': list(self.processed_dates),
                'performance_history': self.script_performance_history,
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'stake_per_number': self.stake_per_number,
                'numbers_played': self.numbers_played
            }
            with open(self.WEIGHTS_FILE, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving weights: {e}")
    
    def initialize_default_weights(self):
        """Initialize model weights for all scripts"""
        for script in ['scr1', 'scr2', 'scr3', 'scr4', 'scr6', 'scr7', 'scr8', 'scr9', 'scr10']:
            for slot in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
                model_id = f"{script}_{slot}"
                self.model_weights[model_id] = {
                    'weight': 0.3,
                    'overall_accuracy': 0.0,
                    'total_hits': 0,
                    'total_attempts': 0,
                    'weight_history': [0.3],
                    'performance_history': [],
                    'last_updated': datetime.now().strftime('%Y-%m-%d')
                }
        self.save_weights_to_json()
    
    def update_patterns_from_data(self, df, lookback_days=90):
        """Auto-update hot/cold patterns from recent data"""
        if df.empty:
            return
        
        cutoff_date = df['date'].max() - timedelta(days=lookback_days)
        recent_df = df[df['date'] >= cutoff_date]
        
        if len(recent_df) < 30:
            return
        
        # Update slot-specific patterns
        for slot_id, slot_name in self.slot_names.items():
            slot_data = recent_df[recent_df['slot'] == slot_id]
            if len(slot_data) < 10:
                continue
            
            numbers = slot_data['number'].tolist()
            freq = Counter(numbers)
            
            self.SLOT_HOT[slot_name] = [num for num, _ in freq.most_common(10)]
            
            if len(freq) >= 20:
                self.SLOT_COLD[slot_name] = [num for num, _ in freq.most_common()[-10:]]
        
        # Update global multi-slot hot numbers
        all_freq = Counter(recent_df['number'])
        self.GLOBAL_MULTI_SLOT_HOT = [num for num, _ in all_freq.most_common(20)]
    
    def load_data(self, file_path):
        """Load and preprocess data"""
        try:
            df = load_results_excel(file_path)
            return self._ensure_long_format(df)
        except Exception as e:
            print(f"Error loading data: {e}")
            raise
    
    def _ensure_long_format(self, df):
        """Convert wide format to long format"""
        if 'slot' in df.columns and 'number' in df.columns:
            return df[['date', 'slot', 'number']]
        
        wide_df = df.copy()
        if 'DATE' in wide_df.columns:
            wide_df['date'] = pd.to_datetime(wide_df['DATE'], errors='coerce')
        
        slot_cols = [c for c in ['FRBD', 'GZBD', 'GALI', 'DSWR'] if c in wide_df.columns]
        long_parts = []
        
        for col in slot_cols:
            part = wide_df[['date', col]].copy()
            part = part.rename(columns={col: 'number'})
            part['slot'] = self.slot_name_to_id.get(col, col)
            long_parts.append(part)
        
        long_df = pd.concat(long_parts, ignore_index=True)
        long_df['number'] = pd.to_numeric(long_df['number'], errors='coerce')
        long_df = long_df.dropna(subset=['date', 'slot', 'number'])
        long_df['slot'] = long_df['slot'].astype(int)
        long_df['number'] = long_df['number'].astype(int) % 100
        
        return long_df[['date', 'slot', 'number']]
    
    def get_prediction_date(self, df):
        """Get next prediction date, skipping month-end if needed"""
        last_date = df['date'].max().date()
        next_date = last_date + timedelta(days=1)
        
        last_day = calendar.monthrange(next_date.year, next_date.month)[1]
        if next_date.day == last_day:
            if next_date.month == 12:
                next_date = datetime(next_date.year + 1, 1, 1).date()
            else:
                next_date = datetime(next_date.year, next_date.month + 1, 1).date()
        
        return next_date
    
    # ========== ORIGINAL SCRIPTS (PRESERVED) ==========
    def generate_scr1_predictions(self, df, target_date, top_k=15):
        """SCR1: EWMA with transitions"""
        comps = self._scr1_build_components(df, halflife_slot=30.0)
        dow = pd.Timestamp(target_date).dayofweek
        
        rows = []
        for s in [1, 2, 3, 4]:
            sc = self._scr1_scores_for_slot(comps, dow, s)
            picks = sorted(sc.items(), key=lambda x: x[1], reverse=True)[:top_k]
            for rank, (num, score) in enumerate(picks, start=1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': s,
                    'rank': rank,
                    'number': f"{int(num)%100:02d}",
                    'source': 'scr1'
                })
        return pd.DataFrame(rows)
    
    def generate_scr2_predictions(self, df, target_date, top_k=15):
        """SCR2: Weighted frequency with gaps"""
        rows = []
        for slot in [1, 2, 3, 4]:
            slot_pred = self._scr2_ensemble_scoring(df, slot, top_k)
            for rank, (number, confidence) in enumerate(slot_pred, 1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': slot,
                    'rank': rank,
                    'number': f"{number:02d}",
                    'source': 'scr2'
                })
        return pd.DataFrame(rows)
    
    def generate_scr3_predictions(self, df, target_date, top_k=15):
        """SCR3: Frequency + Gap analysis"""
        rows = []
        for slot in [1, 2, 3, 4]:
            slot_data = df[df['slot'] == slot]
            numbers = slot_data['number'].tolist()
            pred_numbers = self._scr3_ensemble_prediction(numbers, top_k)
            for rank, number in enumerate(pred_numbers, 1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': slot,
                    'rank': rank,
                    'number': f"{number:02d}",
                    'source': 'scr3'
                })
        return pd.DataFrame(rows)
    
    def generate_scr4_predictions(self, df, target_date, top_k=15):
        """SCR4: Bayesian + Pattern mining"""
        rows = []
        for slot in [1, 2, 3, 4]:
            slot_data = df[df['slot'] == slot]
            numbers = slot_data['number'].tolist()
            pred_numbers = self._scr4_advanced_ensemble(numbers, top_k)
            for rank, number in enumerate(pred_numbers, 1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': slot,
                    'rank': rank,
                    'number': f"{number:02d}",
                    'source': 'scr4'
                })
        return pd.DataFrame(rows)
    
    def generate_scr5_predictions(self, df, target_date, top_k=15):
        """SCR5: Same as SCR4"""
        return self.generate_scr4_predictions(df, target_date, top_k)
    
    def generate_scr6_predictions(self, df, target_date, top_k=15):
        """SCR6: LSTM + Ensemble"""
        rows = []
        for slot in [1, 2, 3, 4]:
            slot_data = df[df['slot'] == slot]
            numbers = slot_data['number'].tolist()
            pred_numbers = self._scr6_advanced_ensemble(numbers, top_k)
            for rank, number in enumerate(pred_numbers, 1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': slot,
                    'rank': rank,
                    'number': f"{number:02d}",
                    'source': 'scr6'
                })
        return pd.DataFrame(rows)
    
    def generate_scr7_predictions(self, df, target_date, top_k=15):
        """SCR7: Cross-slot voting"""
        rows = []
        for slot in [1, 2, 3, 4]:
            slot_name = self.slot_names[slot]
            slot_data = df[df['slot'] == slot]
            numbers = slot_data['number'].tolist()
            
            # Get predictions from different strategies
            freq_pred = self._scr4_bayesian_probability(numbers, 10)
            gap_pred = self._scr4_confidence_gap_analysis(numbers, 10)
            pattern_pred = self._scr4_advanced_pattern_mining(numbers, 10)
            
            # Combine with weights
            combined = Counter()
            for rank, num in enumerate(freq_pred):
                combined[num] += 0.4 * (10 - rank) / 10
            for rank, num in enumerate(gap_pred):
                combined[num] += 0.3 * (10 - rank) / 10
            for rank, num in enumerate(pattern_pred):
                combined[num] += 0.3 * (10 - rank) / 10
            
            pred_numbers = [num for num, _ in combined.most_common(top_k)]
            
            for rank, number in enumerate(pred_numbers, 1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': slot,
                    'rank': rank,
                    'number': f"{number:02d}",
                    'source': 'scr7'
                })
        return pd.DataFrame(rows)
    
    def generate_scr8_predictions(self, df, target_date, top_k=15):
        """SCR8: Pattern-based scoring"""
        rows = []
        for slot in [1, 2, 3, 4]:
            slot_name = self.slot_names[slot]
            slot_data = df[df['slot'] == slot]
            numbers = slot_data['number'].tolist()
            
            if len(numbers) < 10:
                freq = Counter(numbers)
                pred_numbers = [num for num, _ in freq.most_common(top_k)]
            else:
                base_scores = Counter()
                
                bayesian_pred = self._scr4_bayesian_probability(numbers, 20)
                for rank, num in enumerate(bayesian_pred):
                    base_scores[num] += 0.4 * (20 - rank) / 20
                
                gap_pred = self._scr4_confidence_gap_analysis(numbers, 20)
                for rank, num in enumerate(gap_pred):
                    base_scores[num] += 0.3 * (20 - rank) / 20
                
                pattern_pred = self._scr4_advanced_pattern_mining(numbers, 20)
                for rank, num in enumerate(pattern_pred):
                    base_scores[num] += 0.3 * (20 - rank) / 20
                
                pattern_scores = self._scr8_pattern_based_scoring(slot_name, numbers, base_scores)
                pred_numbers = [num for num, _ in pattern_scores.most_common(top_k)]
            
            for rank, number in enumerate(pred_numbers, 1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': slot,
                    'rank': rank,
                    'number': f"{number:02d}",
                    'source': 'scr8'
                })
        return pd.DataFrame(rows)
    
    def generate_scr9_predictions(self, df, target_date, top_k=15):
        """SCR9: Monte Carlo simulation"""
        rows = []
        for slot in [1, 2, 3, 4]:
            slot_name = self.slot_names[slot]
            slot_data = df[df['slot'] == slot]
            numbers = slot_data['number'].tolist()
            
            if len(numbers) < 20:
                freq = Counter(numbers)
                pred_numbers = [num for num, _ in freq.most_common(top_k)]
            else:
                # Monte Carlo simulation
                n_simulations = 1000
                predictions = []
                
                for _ in range(n_simulations):
                    transitions = {}
                    for i in range(1, len(numbers)):
                        prev, curr = numbers[i-1], numbers[i]
                        if prev not in transitions:
                            transitions[prev] = []
                        transitions[prev].append(curr)
                    
                    current = numbers[-1]
                    path = [current]
                    
                    for step in range(5):
                        if current in transitions and transitions[current]:
                            next_num = np.random.choice(transitions[current])
                            path.append(next_num)
                            current = next_num
                        else:
                            break
                    
                    predictions.append(path[-1] if len(path) > 1 else numbers[-1])
                
                # Cross-slot correlation
                cross_correlation = Counter()
                for other_slot in [1, 2, 3, 4]:
                    if other_slot == slot:
                        continue
                    other_data = df[df['slot'] == other_slot]
                    other_numbers = other_data['number'].tolist()
                    
                    if len(other_numbers) > 10:
                        for i in range(min(len(numbers), len(other_numbers))):
                            if numbers[i] == other_numbers[i]:
                                cross_correlation[numbers[i]] += 1
                
                # Combine
                mc_counter = Counter(predictions)
                combined_scores = Counter()
                
                for num in range(100):
                    score = mc_counter.get(num, 0) / n_simulations
                    score += cross_correlation.get(num, 0) * 0.1
                    
                    for other_slot_name, hot_list in self.SLOT_HOT.items():
                        if other_slot_name != slot_name and num in hot_list:
                            score += 0.3
                    
                    if score > 0:
                        combined_scores[num] = score
                
                pred_numbers = [num for num, _ in combined_scores.most_common(top_k)]
            
            for rank, number in enumerate(pred_numbers, 1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': slot,
                    'rank': rank,
                    'number': f"{number:02d}",
                    'source': 'scr9'
                })
        return pd.DataFrame(rows)
    
    def generate_scr10_predictions(self, df, target_date, top_k=15):
        """SCR10: Genetic Algorithm"""
        rows = []
        for slot in [1, 2, 3, 4]:
            slot_name = self.slot_names[slot]
            slot_data = df[df['slot'] == slot]
            numbers = slot_data['number'].tolist()
            
            if len(numbers) < 30:
                freq = Counter(numbers[-20:])
                pred_numbers = [num for num, _ in freq.most_common(top_k)]
            else:
                # Genetic Algorithm
                population_size = 50
                generations = 20
                mutation_rate = 0.1
                
                population = []
                for _ in range(population_size):
                    if random.random() < 0.3:
                        individual = random.sample(range(100), top_k)
                    elif random.random() < 0.6:
                        individual = []
                        hot_nums = self.SLOT_HOT[slot_name][:min(10, len(self.SLOT_HOT[slot_name]))]
                        individual.extend(hot_nums)
                        s40_list = list(self.S40_numbers)
                        if len(s40_list) > 0:
                            individual.extend(random.sample(s40_list, min(5, len(s40_list))))
                        while len(individual) < top_k:
                            num = random.randint(0, 99)
                            if num not in individual:
                                individual.append(num)
                    else:
                        freq_counts = Counter(numbers[-50:])
                        individual = [num for num, _ in freq_counts.most_common(top_k)]
                    
                    population.append(individual[:top_k])
                
                for generation in range(generations):
                    fitness_scores = []
                    for individual in population:
                        fitness = self._evaluate_ga_fitness(individual, numbers, top_k)
                        fitness_scores.append((individual, fitness))
                    
                    fitness_scores.sort(key=lambda x: x[1], reverse=True)
                    elite_size = max(2, population_size // 5)
                    elite = [ind for ind, _ in fitness_scores[:elite_size]]
                    
                    new_population = elite.copy()
                    
                    while len(new_population) < population_size:
                        parent1 = random.choice(elite)
                        parent2 = random.choice(elite)
                        
                        child = []
                        for i in range(top_k):
                            if random.random() < 0.5:
                                if parent1[i] not in child:
                                    child.append(parent1[i])
                            else:
                                if parent2[i] not in child:
                                    child.append(parent2[i])
                        
                        while len(child) < top_k:
                            num = random.randint(0, 99)
                            if num not in child:
                                child.append(num)
                        
                        if random.random() < mutation_rate:
                            idx = random.randint(0, top_k - 1)
                            new_num = random.randint(0, 99)
                            while new_num in child:
                                new_num = random.randint(0, 99)
                            child[idx] = new_num
                        
                        new_population.append(child[:top_k])
                    
                    population = new_population[:population_size]
                
                best_individual = max(population, key=lambda ind: self._evaluate_ga_fitness(ind, numbers, top_k))
                pred_numbers = best_individual[:top_k]
            
            boosted_predictions = self._apply_pattern_boost(numbers, pred_numbers)
            
            for rank, number in enumerate(boosted_predictions, 1):
                rows.append({
                    'date': target_date.strftime('%Y-%m-%d'),
                    'slot': slot,
                    'rank': rank,
                    'number': f"{number:02d}",
                    'source': 'scr10'
                })
        return pd.DataFrame(rows)
    
    # ========== HELPER FUNCTIONS (PRESERVED) ==========
    def _scr1_ewma_weights(self, n, halflife=30.0):
        if n <= 0: return []
        idx = np.arange(n)
        w = 0.5 ** ((n-1 - idx)/halflife)
        s = w.sum()
        return (w / s) if s > 0 else np.ones(n)/n
    
    def _scr1_normalize(self, scores):
        if not scores: return {}
        arr = np.array(list(scores.values()), dtype=float)
        if np.all(arr == 0): return {k: 0.0 for k in scores}
        mn, mx = float(arr.min()), float(arr.max())
        if mx - mn < 1e-12: return {k: 0.0 for k in scores}
        return {k: (float(v)-mn)/(mx-mn) for k, v in scores.items()}
    
    def _scr1_build_components(self, df, halflife_slot=30.0):
        comps = {'rec_slot': {}, 'last_seen': {}, 'trans_prob': {}, 'dow_bonus': {}}
        
        for s in [1, 2, 3, 4]:
            sub = df[df['slot']==s].sort_values('date').reset_index(drop=True)
            if len(sub) == 0:
                comps['rec_slot'][s] = {n: 0.0 for n in range(100)}
                continue
            
            ws = self._scr1_ewma_weights(len(sub), halflife=halflife_slot)
            sub['w'] = ws
            rec = {n: float(sub.loc[sub['number']==n, 'w'].sum()) for n in range(100)}
            comps['rec_slot'][s] = self._scr1_normalize(rec)
            comps['last_seen'][s] = int(sub.loc[len(sub)-1, 'number'])
            
            counts = {i: {j: 1e-3 for j in range(100)} for i in range(100)}
            for k in range(1, len(sub)):
                prev_n = int(sub.loc[k-1, 'number'])
                curr_n = int(sub.loc[k, 'number'])
                counts[prev_n][curr_n] += 1.0
            
            trans = {}
            for i in range(100):
                row = counts[i]
                ssum = sum(row.values())
                trans[i] = {j: (row[j]/ssum) for j in range(100)} if ssum>0 else {j: 0.0 for j in range(100)}
            comps['trans_prob'][s] = trans
        
        df = df.copy()
        df['dow'] = df['date'].dt.dayofweek
        for d in range(7):
            sub = df[df['dow']==d]
            if len(sub) == 0:
                comps['dow_bonus'][d] = {n: 0.0 for n in range(100)}
                continue
            vc = sub['number'].value_counts()
            mx = vc.max()
            comps['dow_bonus'][d] = {int(n): (c/mx) for n, c in vc.items()}
            for n in range(100):
                comps['dow_bonus'][d].setdefault(n, 0.0)
        
        return comps
    
    def _scr1_scores_for_slot(self, comps, target_dow, slot):
        rec = comps['rec_slot'].get(slot, {n: 0.0 for n in range(100)})
        lastn = comps['last_seen'].get(slot, None)
        
        if lastn is None:
            trans = {n: 0.0 for n in range(100)}
        else:
            trans_row = comps['trans_prob'][slot][lastn]
            trans = self._scr1_normalize(trans_row)
        
        dow_s = comps['dow_bonus'].get(target_dow, {n: 0.0 for n in range(100)})
        
        scores = {}
        for n in range(100):
            scores[n] = 0.5*rec.get(n, 0.0) + 0.35*trans.get(n, 0.0) + 0.15*dow_s.get(n, 0.0)
        
        return scores
    
    def _scr2_ensemble_scoring(self, df, slot, top_k=15):
        slot_data = df[df['slot'] == slot]
        numbers = slot_data['number'].tolist()
        
        if len(numbers) < 10:
            freq = Counter(numbers)
            return [(num, freq.get(num, 0)/len(numbers)) for num in range(100)][:top_k]
        
        weights = np.exp(np.linspace(0, 1, min(60, len(numbers))))
        weights = weights / weights.sum()
        weighted_freq = {}
        
        for i, num in enumerate(numbers[-60:]):
            weight = weights[i] if i < len(weights) else 1.0
            weighted_freq[num] = weighted_freq.get(num, 0) + weight
        
        scores = {}
        for num in range(100):
            score = weighted_freq.get(num, 0) * 0.4
            
            positions = [i for i, n in enumerate(numbers) if n == num]
            if len(positions) > 1:
                gaps = [positions[i] - positions[i-1] for i in range(1, len(positions))]
                avg_gap = np.mean(gaps)
                current_gap = len(numbers) - positions[-1]
                score += min(current_gap / avg_gap, 3.0) * 0.25 if avg_gap > 0 else 0
            
            if numbers:
                transitions = {}
                for i in range(1, len(numbers)):
                    prev, curr = numbers[i-1], numbers[i]
                    if prev not in transitions:
                        transitions[prev] = {}
                    transitions[prev][curr] = transitions[prev].get(curr, 0) + 1
                
                if numbers[-1] in transitions and num in transitions[numbers[-1]]:
                    total = sum(transitions[numbers[-1]].values())
                    score += (transitions[numbers[-1]][num] / total) * 0.15
            
            if score > 0:
                scores[num] = score
        
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {num: score/max_score for num, score in scores.items()}
        
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    
    def _scr3_ensemble_prediction(self, numbers, top_k=15):
        if len(numbers) < 10:
            freq = Counter(numbers)
            return [num for num, count in freq.most_common(top_k)]
        
        window = min(30, len(numbers))
        recent_data = numbers[-window:]
        weights = np.exp(np.linspace(0, 1, window))
        weights = weights / weights.sum()
        
        number_counts = {}
        for idx, num in enumerate(recent_data):
            weight = weights[idx] if idx < len(weights) else 1.0
            number_counts[num] = number_counts.get(num, 0) + weight
        
        freq_pred = [num for num, _ in sorted(number_counts.items(), key=lambda x: x[1], reverse=True)[:top_k]]
        
        positions = {}
        for i, num in enumerate(numbers):
            if num not in positions:
                positions[num] = []
            positions[num].append(i)
        
        gap_scores = {}
        current_idx = len(numbers) - 1
        for num in range(100):
            if num in positions and len(positions[num]) > 1:
                gaps = [positions[num][i] - positions[num][i-1] for i in range(1, len(positions[num]))]
                avg_gap = np.mean(gaps)
                current_gap = current_idx - positions[num][-1]
                gap_scores[num] = current_gap / avg_gap if avg_gap > 0 else 10.0
            else:
                gap_scores[num] = 10.0
        
        gap_pred = [num for num, _ in sorted(gap_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]]
        
        combined_scores = defaultdict(float)
        for rank, num in enumerate(freq_pred):
            combined_scores[num] += 0.5 * (len(freq_pred) - rank) / len(freq_pred)
        for rank, num in enumerate(gap_pred):
            combined_scores[num] += 0.5 * (len(gap_pred) - rank) / len(gap_pred)
        
        final_predictions = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return [num for num, _ in final_predictions[:top_k]]
    
    def _scr4_bayesian_probability(self, numbers, top_k):
        windows = [30, 60, 90, 180]
        alpha = 1.0
        combined_probs = {}
        
        for window in windows:
            if len(numbers) >= window:
                recent = numbers[-window:]
                freq = Counter(recent)
                total = len(recent)
                for num in range(100):
                    count = freq.get(num, 0)
                    prob = (count + alpha) / (total + 100 * alpha)
                    combined_probs[num] = combined_probs.get(num, 0) + prob
        
        if not combined_probs:
            freq = Counter(numbers)
            total = len(numbers)
            for num in range(100):
                count = freq.get(num, 0)
                combined_probs[num] = (count + alpha) / (total + 100 * alpha)
        
        sorted_probs = sorted(combined_probs.items(), key=lambda x: x[1], reverse=True)
        return [num for num, _ in sorted_probs[:top_k]]
    
    def _scr4_confidence_gap_analysis(self, numbers, top_k):
        positions = {}
        for i, num in enumerate(numbers):
            if num not in positions:
                positions[num] = []
            positions[num].append(i)
        
        gap_scores = {}
        current_idx = len(numbers) - 1
        
        for num in range(100):
            if num in positions and len(positions[num]) > 2:
                gaps = [positions[num][i] - positions[num][i-1] for i in range(1, len(positions[num]))]
                avg_gap = np.mean(gaps)
                std_gap = np.std(gaps)
                current_gap = current_idx - positions[num][-1]
                
                if current_gap > avg_gap:
                    confidence = min((current_gap - avg_gap) / (std_gap + 1), 3.0) / 3.0
                else:
                    confidence = 0.1
                    
                gap_scores[num] = confidence
            else:
                gap_scores[num] = 0.5
        
        due_numbers = sorted(gap_scores.items(), key=lambda x: x[1], reverse=True)
        return [num for num, _ in due_numbers[:top_k]]
    
    def _scr4_advanced_pattern_mining(self, numbers, top_k):
        sequences = defaultdict(list)
        for length in [2, 3, 4]:
            for i in range(len(numbers) - length):
                seq = tuple(numbers[i:i+length])
                next_val = numbers[i+length]
                sequences[seq].append(next_val)
        
        predictions = []
        for length in [4, 3, 2]:
            if len(numbers) >= length:
                recent_seq = tuple(numbers[-length:])
                if recent_seq in sequences:
                    next_vals = sequences[recent_seq]
                    counter = Counter(next_vals)
                    predictions.extend([num for num, _ in counter.most_common(3)])
        
        if not predictions:
            freq = Counter(numbers[-30:])
            predictions = [num for num, _ in freq.most_common(top_k)]
        
        return predictions[:top_k]
    
    def _scr4_advanced_ensemble(self, numbers, top_k=15):
        if len(numbers) < 10:
            freq = Counter(numbers)
            return [num for num, _ in freq.most_common(top_k)]
        
        strategies = {
            'bayesian': (self._scr4_bayesian_probability(numbers, top_k), 0.25),
            'gap_analysis': (self._scr4_confidence_gap_analysis(numbers, top_k), 0.20),
            'patterns': (self._scr4_advanced_pattern_mining(numbers, top_k), 0.20),
        }
        
        final_scores = defaultdict(float)
        for strategy_name, (predictions, weight) in strategies.items():
            for rank, num in enumerate(predictions):
                position_weight = (len(predictions) - rank) / len(predictions)
                final_scores[num] += weight * position_weight
        
        final_predictions = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        return [num for num, _ in final_predictions[:top_k]]
    
    def build_lstm_model(self, lookback=30):
        if lookback in self.lstm_models:
            return self.lstm_models[lookback]
            
        model = Sequential([
            Bidirectional(LSTM(128, return_sequences=True), input_shape=(lookback, 1)),
            Dropout(0.3),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.3),
            LSTM(32),
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        self.lstm_models[lookback] = model
        return model
    
    def _scr6_advanced_ensemble(self, numbers, top_k=15):
        if len(numbers) < 30:
            freq = Counter(numbers)
            return [num for num, _ in freq.most_common(top_k)]
        
        strategies = {}
        
        # LSTM Prediction
        if len(numbers) >= 60:
            try:
                lookback = 30
                scaler = MinMaxScaler()
                scaled_data = scaler.fit_transform(np.array(numbers).reshape(-1, 1))
                
                X, y = [], []
                for i in range(lookback, len(scaled_data)):
                    X.append(scaled_data[i-lookback:i, 0])
                    y.append(scaled_data[i, 0])
                
                X, y = np.array(X), np.array(y)
                X = X.reshape(X.shape[0], X.shape[1], 1)
                
                split_idx = int(0.8 * len(X))
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
                
                model = self.build_lstm_model(lookback)
                early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
                model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=32, callbacks=[early_stop], verbose=0)
                
                last_sequence = scaled_data[-lookback:]
                last_sequence = last_sequence.reshape(1, lookback, 1)
                next_pred_scaled = model.predict(last_sequence, verbose=0)
                next_pred = scaler.inverse_transform(next_pred_scaled)[0, 0]
                next_pred = int(np.clip(np.round(next_pred), 0, 99))
                
                base_predictions = []
                for offset in range(-top_k//2, top_k//2 + 1):
                    pred_num = (next_pred + offset) % 100
                    if pred_num not in base_predictions:
                        base_predictions.append(pred_num)
                
                strategies['lstm'] = (base_predictions[:top_k], 0.15)
            except:
                pass
        
        strategies['bayesian'] = (self._scr4_bayesian_probability(numbers, top_k), 0.15)
        strategies['gap_analysis'] = (self._scr4_confidence_gap_analysis(numbers, top_k), 0.15)
        strategies['patterns'] = (self._scr4_advanced_pattern_mining(numbers, top_k), 0.10)
        
        final_scores = defaultdict(float)
        for strategy_name, (predictions, weight) in strategies.items():
            reliability = 0.9 * min(len(numbers) / 100, 1.0)
            adjusted_weight = weight * reliability
            
            for rank, num in enumerate(predictions):
                position_weight = (len(predictions) - rank) / len(predictions)
                final_scores[num] += adjusted_weight * position_weight
        
        final_predictions = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        predictions_list = [num for num, _ in final_predictions[:top_k*2]]
        
        ranges = {'low': [n for n in predictions_list if 0 <= n <= 33],
                 'medium': [n for n in predictions_list if 34 <= n <= 66],
                 'high': [n for n in predictions_list if 67 <= n <= 99]}
        
        selected = []
        for range_name in ['low', 'medium', 'high']:
            if ranges[range_name]:
                selected.append(ranges[range_name][0])
        
        s40_candidates = [n for n in predictions_list if n in self.S40_numbers and n not in selected]
        if s40_candidates and len(selected) < top_k:
            selected.append(s40_candidates[0])
        
        remaining = top_k - len(selected)
        if remaining > 0:
            for num in predictions_list:
                if num not in selected and len(selected) < top_k:
                    selected.append(num)
        
        return selected[:top_k]
    
    def get_opposite(self, n):
        if n < 10:
            return n * 10
        else:
            tens = n // 10
            ones = n % 10
            return ones * 10 + tens
    
    def _scr8_pattern_based_scoring(self, slot_name, numbers, base_models_score):
        scores = Counter()
        
        for num in range(100):
            score = 0.0
            score += base_models_score.get(num, 0.0)
            
            if num in self.SLOT_HOT[slot_name]:
                score += 2.0
            if num in self.SLOT_COLD[slot_name]:
                score -= 1.0
            
            if num in self.GLOBAL_MULTI_SLOT_HOT:
                score += 1.0
            
            if num in self.S40_numbers:
                score += 0.5
            
            opposite_num = self.get_opposite(num)
            for other_slot, hot_list in self.SLOT_HOT.items():
                if other_slot == slot_name:
                    continue
                if opposite_num in hot_list:
                    score += 0.7
            
            if score > 0:
                scores[num] = score
        
        return scores
    
    def _evaluate_ga_fitness(self, individual, historical_numbers, top_k):
        if len(historical_numbers) < 20:
            return 0.5
        
        test_size = max(10, len(historical_numbers) // 5)
        test_data = historical_numbers[-test_size:]
        train_data = historical_numbers[:-test_size]
        
        if len(train_data) < 20:
            return 0.5
        
        hits = 0
        for i in range(1, len(test_data)):
            if test_data[i] in individual:
                hits += 1
        
        accuracy = hits / (len(test_data) - 1)
        
        unique_numbers = len(set(individual))
        diversity_bonus = unique_numbers / top_k
        
        pattern_bonus = 0
        for num in individual[:10]:
            if num in self.S40_numbers:
                pattern_bonus += 0.05
        
        return 0.6 * accuracy + 0.3 * diversity_bonus + 0.1 * min(pattern_bonus, 0.5)
    
    def _apply_pattern_boost(self, numbers, predictions):
        if not predictions:
            return predictions
        
        boosted = Counter()
        
        for num in predictions:
            score = 1.0
            
            if num in self.S40_numbers:
                score += 0.3
            
            for pattern_name, pattern_set in self.pattern_3digit.items():
                if num in pattern_set:
                    score += 0.2
                    break
            
            for pattern_name, pattern_set in self.pattern_4digit.items():
                if num in pattern_set:
                    score += 0.3
                    break
            
            for slot_name in self.SLOT_HOT:
                if num in self.SLOT_HOT[slot_name]:
                    score += 0.4
            
            boosted[num] = score
        
        sorted_predictions = [num for num, _ in boosted.most_common(len(predictions))]
        return sorted_predictions[:len(predictions)]
    
    # ========== WEIGHT UPDATING SYSTEM ==========
    def calculate_script_score(self, script_name, slot_name, predicted_numbers, actual_result):
        if actual_result is None:
            return 0.0
        
        if isinstance(actual_result, str):
            actual_result = int(actual_result)
        
        for rank, num in enumerate(predicted_numbers, start=1):
            if num == actual_result:
                return (15 - rank + 1) / 15
        
        return 0.0
    
    def process_historical_predictions_for_weights(self):
        try:
            actual_df = pd.read_excel('number prediction learn.xlsx')
            if 'DATE' in actual_df.columns:
                actual_df['date'] = pd.to_datetime(actual_df['DATE'])
            else:
                actual_df['date'] = pd.to_datetime(actual_df['date'])
        except Exception as e:
            print(f"Error loading actual results: {e}")
            return
        
        prediction_files = list(self.COMBINED_DIR.glob("ultimate_predictions_*.xlsx"))
        if not prediction_files:
            return
        
        prediction_files.sort()
        
        for pred_file in prediction_files:
            date_str = pred_file.stem.replace("ultimate_predictions_", "")
            
            if date_str in self.processed_dates:
                continue
            
            try:
                try:
                    pred_df = pd.read_excel(pred_file, sheet_name='Predictions_Detailed_All')
                except:
                    pred_df = pd.read_excel(pred_file, sheet_name='Predictions_Detailed')
                
                if 'source' not in pred_df.columns:
                    continue
                
                date_obj = pd.to_datetime(date_str)
                actual_for_date = actual_df[actual_df['date'].dt.date == date_obj.date()]
                
                if actual_for_date.empty:
                    continue
                
                for slot_id, slot_name in self.slot_names.items():
                    actual_columns = [col for col in ['FRBD', 'GZBD', 'GALI', 'DSWR'] if col in actual_for_date.columns]
                    
                    for actual_col in actual_columns:
                        if actual_col.upper() == slot_name.upper():
                            actual_result = actual_for_date[actual_col].iloc[0]
                            
                            if pd.isna(actual_result) or str(actual_result).upper() == 'XX':
                                continue
                            
                            slot_preds = pred_df[pred_df['slot'] == slot_name]
                            if slot_preds.empty:
                                slot_preds = pred_df[pred_df['slot'] == slot_id]
                            
                            if slot_preds.empty:
                                continue
                            
                            for script_name in ['scr1', 'scr2', 'scr3', 'scr4', 'scr6', 'scr7', 'scr8', 'scr9', 'scr10']:
                                script_preds = slot_preds[slot_preds['source'] == script_name]
                                
                                if not script_preds.empty:
                                    predicted_numbers = []
                                    for num in script_preds.sort_values('rank').head(15)['number'].tolist():
                                        try:
                                            predicted_numbers.append(int(num))
                                        except:
                                            continue
                                    
                                    score = self.calculate_script_score(script_name, slot_name, predicted_numbers, actual_result)
                                    
                                    model_id = f"{script_name}_{slot_name}"
                                    if model_id in self.model_weights:
                                        # Update performance history
                                        perf_entry = {
                                            'date': date_str,
                                            'hit': score > 0,
                                            'score': score,
                                            'actual': actual_result,
                                            'predicted': predicted_numbers[:5]
                                        }
                                        
                                        if 'performance_history' not in self.model_weights[model_id]:
                                            self.model_weights[model_id]['performance_history'] = []
                                        self.model_weights[model_id]['performance_history'].append(perf_entry)
                                        
                                        # Keep only last 30 days of history
                                        if len(self.model_weights[model_id]['performance_history']) > 30:
                                            self.model_weights[model_id]['performance_history'] = self.model_weights[model_id]['performance_history'][-30:]
                                        
                                        old_weight = self.model_weights[model_id]['weight']

                                        # NEW AGGRESSIVE WEIGHT UPDATE
                                        if score > 0:
                                            # Hit - Boost weight significantly
                                            new_weight = min(0.8, old_weight * 1.5)  # 50% increase
                                        else:
                                            # Miss - Reduce weight aggressively
                                            new_weight = max(0.05, old_weight * 0.5)  # 50% decrease

                                        # Also add performance-based adjustment
                                        if 'performance_history' in self.model_weights[model_id]:
                                            perf_history = self.model_weights[model_id]['performance_history']
                                            if len(perf_history) >= 3:
                                                recent_perf = perf_history[-3:]  # Last 3 attempts
                                                recent_hits = sum(1 for p in recent_perf if p.get('hit', False))
        
                                                if recent_hits >= 2:  # Good performer last 3 tries
                                                    new_weight = max(0.3, new_weight)  # Minimum 0.3
                                                elif recent_hits == 0:  # Consistently bad
                                                    new_weight = max(0.05, new_weight * 0.3)  # Reduce to 30%
                                        
                                        # Update weight history
                                        if 'weight_history' not in self.model_weights[model_id]:
                                            self.model_weights[model_id]['weight_history'] = [old_weight]
                                        self.model_weights[model_id]['weight_history'].append(new_weight)
                                        
                                        self.model_weights[model_id]['weight'] = new_weight
                                        self.model_weights[model_id]['total_attempts'] = self.model_weights[model_id].get('total_attempts', 0) + 1
                                        if score > 0:
                                            self.model_weights[model_id]['total_hits'] = self.model_weights[model_id].get('total_hits', 0) + 1
                                        self.model_weights[model_id]['overall_accuracy'] = (
                                            self.model_weights[model_id].get('total_hits', 0) / 
                                            max(1, self.model_weights[model_id].get('total_attempts', 0))
                                        )
                                        self.model_weights[model_id]['last_updated'] = date_str
                
                self.processed_dates.add(date_str)
                
            except Exception as e:
                continue
        
        self.save_weights_to_json()
    
    def get_slot_roi_and_classification(self):
        try:
            if self.PNL_FILE.exists():
                per_slot_df = pd.read_excel(self.PNL_FILE, sheet_name='Per-Slot P&L')
                
                slot_stats = {}
                for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
                    slot_data = per_slot_df[per_slot_df['Slot'] == slot_name.lower()]
                    if not slot_data.empty:
                        total_stake = slot_data['Stake (₹)'].sum()
                        total_return = slot_data['Return (₹)'].sum()
                        if total_stake > 0:
                            roi = ((total_return - total_stake) / total_stake) * 100
                        else:
                            roi = 0.0
                        
                        if roi > 15:
                            classification = "hero"
                        elif roi < 0:
                            classification = "weak"
                        else:
                            classification = "neutral"
                        
                        slot_stats[slot_name] = {'roi': roi, 'classification': classification}
                    else:
                        slot_stats[slot_name] = {'roi': 0.0, 'classification': "neutral"}
                
                self.slot_roi = {slot: slot_stats[slot]['roi'] for slot in slot_stats}
                self.slot_classification = {slot: slot_stats[slot]['classification'] for slot in slot_stats}
                
                return slot_stats
            else:
                return {slot: {'roi': 0.0, 'classification': 'neutral'} for slot in ['FRBD', 'GZBD', 'GALI', 'DSWR']}
        except Exception as e:
            return {slot: {'roi': 0.0, 'classification': 'neutral'} for slot in ['FRBD', 'GZBD', 'GALI', 'DSWR']}
    
    def get_top_scripts(self, n=3):
        top_scripts = {}
        
        for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
            slot_scripts = []
            for script in ['scr1', 'scr2', 'scr3', 'scr4', 'scr6', 'scr7', 'scr8', 'scr9', 'scr10']:
                model_id = f"{script}_{slot_name}"
                if model_id in self.model_weights:
                    weight = self.model_weights[model_id]['weight']
                    accuracy = self.model_weights[model_id].get('overall_accuracy', 0.0)
                    attempts = self.model_weights[model_id].get('total_attempts', 0)
                    hits = self.model_weights[model_id].get('total_hits', 0)
                    slot_scripts.append({
                        'script': script,
                        'weight': weight,
                        'accuracy': accuracy,
                        'hits': hits,
                        'attempts': attempts
                    })
            
            slot_scripts.sort(key=lambda x: x['weight'], reverse=True)
            top_scripts[slot_name] = slot_scripts[:n]
        
        return top_scripts
    
    # ========== MERGING LOGIC ==========
    def weighted_merge_predictions(self, predictions_list, target_count=50):
        all_predictions = []
        
        for pred_df in predictions_list:
            for _, row in pred_df.iterrows():
                num = int(row['number'])
                rank = int(row['rank'])
                source = row['source']
                slot_id = row['slot']
                
                if slot_id in self.slot_names:
                    slot_name = self.slot_names[slot_id]
                else:
                    slot_name = slot_id
                
                model_id = f"{source}_{slot_name}"
                weight = self.model_weights.get(model_id, {}).get('weight', 0.3)
                
                top_k = 15
                rank_score = (top_k - rank + 1) / top_k
                score = weight * rank_score
                
                all_predictions.append({
                    'number': num,
                    'score': score,
                    'source': source,
                    'rank': rank,
                    'date': row['date'],
                    'slot': slot_id
                })
        
        merged_df = pd.DataFrame(all_predictions)
        grouped = merged_df.groupby(['date', 'slot', 'number'])['score'].sum().reset_index()
        grouped = grouped.sort_values(['date', 'slot', 'score'], ascending=[True, True, False])
        
        final_rows = []
        for (date, slot), group in grouped.groupby(['date', 'slot']):
            unique_numbers = []
            seen = set()
            
            for _, row in group.iterrows():
                num = row['number']
                if num not in seen and len(unique_numbers) < target_count:
                    seen.add(num)
                    unique_numbers.append(num)
            
            if len(unique_numbers) < target_count:
                remaining_numbers = [num for num in range(100) if num not in seen]
                unique_numbers.extend(remaining_numbers[:target_count - len(unique_numbers)])
            
            for rank, num in enumerate(unique_numbers[:target_count], 1):
                final_rows.append({
                    'date': date,
                    'slot': slot,
                    'rank': rank,
                    'number': f"{num:02d}"
                })
        
        return pd.DataFrame(final_rows)
    
    def generate_all_predictions(self, df, predictions_per_slot=50):
        self.update_patterns_from_data(df, lookback_days=90)
        self.process_historical_predictions_for_weights()
        
        target_date = self.get_prediction_date(df)
        
        scr1_preds = self.generate_scr1_predictions(df, target_date, top_k=15)
        scr2_preds = self.generate_scr2_predictions(df, target_date, top_k=15)
        scr3_preds = self.generate_scr3_predictions(df, target_date, top_k=15)
        scr4_preds = self.generate_scr4_predictions(df, target_date, top_k=15)
        scr5_preds = self.generate_scr5_predictions(df, target_date, top_k=15)
        scr6_preds = self.generate_scr6_predictions(df, target_date, top_k=15)
        scr7_preds = self.generate_scr7_predictions(df, target_date, top_k=15)
        scr8_preds = self.generate_scr8_predictions(df, target_date, top_k=15)
        scr9_preds = self.generate_scr9_predictions(df, target_date, top_k=15)
        scr10_preds = self.generate_scr10_predictions(df, target_date, top_k=15)
        
        learning_signals = compute_learning_signals(df)
        for pred_df in [scr1_preds, scr2_preds, scr3_preds, scr4_preds, scr5_preds, 
                       scr6_preds, scr7_preds, scr8_preds, scr9_preds, scr10_preds]:
            pred_df = apply_learning_to_dataframe(
                pred_df, learning_signals,
                slot_col='slot', number_col='number', rank_col='rank'
            )
        
        all_scripts_preds = pd.concat([
            scr1_preds, scr2_preds, scr3_preds, scr4_preds, scr5_preds, 
            scr6_preds, scr7_preds, scr8_preds, scr9_preds, scr10_preds
        ], ignore_index=True)
        
        merged_predictions = self.weighted_merge_predictions(
            [scr1_preds, scr2_preds, scr3_preds, scr4_preds, scr5_preds, 
             scr6_preds, scr7_preds, scr8_preds, scr9_preds, scr10_preds],
            target_count=predictions_per_slot
        )
        
        merged_predictions = apply_learning_to_dataframe(
            merged_predictions, learning_signals,
            slot_col='slot', number_col='number', rank_col='rank'
        )
        # Apply emergency booster if performance is poor
        merged_predictions = self.apply_emergency_booster(merged_predictions)
        if merged_predictions['slot'].dtype in [np.int64, np.int32, int]:
            merged_predictions['slot'] = merged_predictions['slot'].apply(lambda x: self.slot_names[x])
        
        return merged_predictions, target_date, all_scripts_preds
    
    def create_output_file(self, predictions_df, prediction_date, all_scripts_preds=None):
        output_path = self.COMBINED_DIR / f"ultimate_predictions_{prediction_date.strftime('%Y-%m-%d')}.xlsx"
        
        if output_path.exists():
            output_path.unlink()
        
        wide_df = predictions_df.pivot_table(
            index='date',
            columns='slot',
            values='number',
            aggfunc=lambda x: ', '.join(x)
        ).reset_index()
        
        column_order = ['date'] + [self.slot_names[i] for i in [1, 2, 3, 4]]
        wide_df = wide_df.reindex(columns=column_order)
        
        detailed_df = predictions_df.copy()
        detailed_df['score'] = detailed_df['rank'].apply(lambda x: 50 - x + 1)
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            wide_df.to_excel(writer, sheet_name='Predictions_Wide', index=False)
            detailed_df.to_excel(writer, sheet_name='Predictions_Detailed_Merged', index=False)
            
            if all_scripts_preds is not None:
                all_scripts_preds.to_excel(writer, sheet_name='Predictions_Detailed_All', index=False)
        
        return wide_df, output_path
    
    # ========== WEIGHT PERFORMANCE TRACKER METHODS ==========
    
    def get_weight_performance_tracker(self):
        """Get weight performance tracker for last 5 days"""
        tracker_data = {}
        
        for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
            slot_tracker = []
            
            for script in ['scr1', 'scr2', 'scr3', 'scr4', 'scr6', 'scr7', 'scr8', 'scr9', 'scr10']:
                model_id = f"{script}_{slot_name}"
                
                if model_id in self.model_weights:
                    weight_data = self.model_weights[model_id]
                    
                    # Get last 5 days performance
                    perf_history = weight_data.get('performance_history', [])
                    last_5_perf = perf_history[-5:] if len(perf_history) >= 5 else perf_history
                    
                    hits_last_5 = sum(1 for perf in last_5_perf if perf.get('hit', False))
                    total_last_5 = len(last_5_perf)
                    
                    hit_rate = (hits_last_5 / total_last_5 * 100) if total_last_5 > 0 else 0
                    
                    # Get weight change
                    weight_history = weight_data.get('weight_history', [0.3])
                    if len(weight_history) >= 2:
                        weight_change = weight_history[-1] - weight_history[-2]
                    else:
                        weight_change = 0
                    
                    current_weight = weight_data.get('weight', 0.3)
                    
                    slot_tracker.append({
                        'script': script,
                        'hits': hits_last_5,
                        'total': total_last_5,
                        'hit_rate': hit_rate,
                        'weight': current_weight,
                        'weight_change': weight_change,
                        'status': 'STRONG' if hit_rate >= 50 else 'WEAK' if hit_rate < 20 else 'NEUTRAL'
                    })
            
            # Sort by weight (descending)
            slot_tracker.sort(key=lambda x: x['weight'], reverse=True)
            tracker_data[slot_name] = slot_tracker[:3]  # Top 3 only
        
        return tracker_data
    
    def print_weight_performance_tracker(self):
        """Print weight performance tracker"""
        print("\n" + "="*60)
        print("WEIGHT PERFORMANCE TRACKER (Last 5 Days):")
        print("="*60)
        
        tracker_data = self.get_weight_performance_tracker()
        
        for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
            slot_tracker = tracker_data[slot_name]
            
            print(f"\n{slot_name}:")
            for script_data in slot_tracker:
                script = script_data['script']
                hits = script_data['hits']
                total = script_data['total']
                hit_rate = script_data['hit_rate']
                weight = script_data['weight']
                weight_change = script_data['weight_change']
                status = script_data['status']
                
                hit_display = f"{hits}/{total} hits ({hit_rate:.0f}%)"
                weight_change_display = f"{weight_change:+.3f}"
                
                if weight_change > 0:
                    weight_change_display = f"↑{weight_change:+.3f}"
                elif weight_change < 0:
                    weight_change_display = f"↓{weight_change:+.3f}"
                else:
                    weight_change_display = f"→{weight_change:+.3f}"
                
                status_symbol = "✓" if status == 'STRONG' else "⚠️" if status == 'WEAK' else "➜"
                
                print(f"  {status_symbol} {script}: {hit_display} → Weight: {weight:.3f} [{weight_change_display}]")
        
        # Weight Update Logic Verification
        print("\n" + "-"*60)
        print("WEIGHT UPDATE LOGIC VERIFICATION:")
        print("-"*60)
        
        for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
            slot_tracker = tracker_data[slot_name]
            
            for script_data in slot_tracker:
                if script_data['hit_rate'] == 0 and script_data['weight'] > 0.25:
                    print(f"⚠️  {script_data['script']} ({slot_name}): 0% hits but weight {script_data['weight']:.3f} → INVESTIGATE")
                elif script_data['hit_rate'] >= 60 and script_data['weight_change'] < 0:
                    print(f"⚠️  {script_data['script']} ({slot_name}): {script_data['hit_rate']:.0f}% hits but weight decreased → CHECK LOGIC")
                elif script_data['hit_rate'] >= 70 and script_data['weight_change'] > 0:
                    print(f"✓  {script_data['script']} ({slot_name}): {script_data['hit_rate']:.0f}% hits → weight increased correctly")
    
    # ========== PNL VERIFICATION METHODS ==========
    
    def print_pnl_verification(self, latest_day_breakdown):
        """Print PNL verification for latest day"""
        if not latest_day_breakdown:
            return
        
        print("\n" + "="*60)
        print("PNL VERIFICATION (Latest Day):")
        print("="*60)
        
        for slot_data in latest_day_breakdown:
            slot_name = slot_data['Slot'].upper()
            top_numbers = slot_data.get('Top Numbers', [])
            actual = slot_data['Actual']
            direct_hit = slot_data['Direct Hits'] == 1
            andar_hit = slot_data['Andar Hits'] == 1
            bahar_hit = slot_data['Bahar Hits'] == 1
            stake = slot_data['Stake (₹)']
            return_amount = slot_data['Return (₹)']
            profit = slot_data['Profit (₹)']
            
            print(f"\n{slot_name}:")
            print(f"  Top 25: {', '.join(map(str, top_numbers[:10]))}...")
            print(f"  Actual: {actual} → {'Direct Hit ✓' if direct_hit else 'Direct Miss ✗'}")
            
            if direct_hit:
                print(f"  Andar ({actual // 10} from {top_numbers[0] // 10 if top_numbers else 'N/A'}): {'Hit ✓' if andar_hit else 'Miss ✗'}")
                print(f"  Bahar ({actual % 10} from {top_numbers[0] % 10 if top_numbers else 'N/A'}): {'Hit ✓' if bahar_hit else 'Miss ✗'}")
            else:
                actual_tens = actual // 10
                actual_ones = actual % 10
                andar_candidates = slot_data.get('Andar Candidates', [])
                bahar_candidates = slot_data.get('Bahar Candidates', [])
                
                andar_status = 'Hit ✓' if actual_tens in andar_candidates else 'Miss ✗'
                bahar_status = 'Hit ✓' if actual_ones in bahar_candidates else 'Miss ✗'
                
                print(f"  Andar ({actual_tens}): {andar_status}")
                print(f"  Bahar ({actual_ones}): {bahar_status}")
            
            hits = []
            if direct_hit:
                hits.append(f"Direct (₹900)")
            if andar_hit:
                hits.append(f"Andar (₹90)")
            if bahar_hit:
                hits.append(f"Bahar (₹90)")
            
            if hits:
                return_str = " + ".join(hits)
                print(f"  ₹10 on {return_str} = ₹{return_amount} Return")
            else:
                print(f"  Return: ₹{return_amount}")
            
            profit_sign = "+" if profit >= 0 else ""
            print(f"  Stake: ₹{stake}, Profit: ₹{profit_sign}{profit}")
    
    # ========== FEATURE MANAGER ==========
    
    def print_feature_status(self):
        """Print feature status with auto-off mechanism"""
        feature_status = self.feature_manager.get_feature_status()
        
        print("\n" + "="*60)
        print("FEATURE STATUS (Auto-Off):")
        print("="*60)
        
        for feature_name, status_data in feature_status.items():
            enabled = status_data['enabled']
            trials = status_data['trials']
            max_trials = status_data['max_trials']
            success_rate = status_data['success_rate']
            
            status_symbol = "✓" if enabled else "✗"
            status_text = "ON" if enabled else "OFF"
            
            if enabled:
                if trials >= max_trials:
                    if success_rate >= 50:
                        status_text = f"ON ✓ (KEEP - {success_rate:.0f}%)"
                    else:
                        status_text = f"ON ⚠️ (REVIEW - {success_rate:.0f}%)"
                else:
                    status_text = f"ON ({trials}/{max_trials}, {success_rate:.0f}%)"
            else:
                status_text = f"OFF (Failed: {success_rate:.0f}%)"
            
            print(f"  {status_symbol} {feature_name}: {status_text}")
    
    def apply_emergency_booster(self, predictions_df):
        """Emergency booster for poor performance"""
        try:
            # Check if PNL file exists
            if not self.PNL_FILE.exists():
                return predictions_df
            
            # Load last 3 days performance
            pnl_df = pd.read_excel(self.PNL_FILE, sheet_name='Day Total P&L')
            if len(pnl_df) < 2:
                return predictions_df
            
            last_3_profits = pnl_df['Total Profit (₹)'].tail(3).sum()
            
            # If losing consistently (more than ₹500 in last 3 days)
            if last_3_profits < -500:
                print("⚠️ APPLYING EMERGENCY BOOSTER (Poor Performance Detected)")
                
                booster_applied = False
                
                for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
                    slot_mask = predictions_df['slot'] == slot_name
                    if not slot_mask.any():
                        continue
                    
                    # Get current predictions for this slot
                    slot_preds = predictions_df[slot_mask].copy()
                    current_nums = set()
                    
                    for num_str in slot_preds['number']:
                        try:
                            current_nums.add(int(num_str))
                        except:
                            continue
                    
                    # Add 2 hot numbers if not already present
                    hot_nums = self.SLOT_HOT.get(slot_name, [])
                    added_count = 0
                    
                    for num in hot_nums[:5]:  # Top 5 hot numbers
                        if num not in current_nums and added_count < 2:
                            # Create new row
                            new_rank = len(slot_preds) + 1 + added_count
                            new_row = pd.DataFrame([{
                                'date': slot_preds.iloc[0]['date'],
                                'slot': slot_name,
                                'rank': new_rank,
                                'number': f"{int(num):02d}"
                            }])
                            
                            # Add to predictions
                            predictions_df = pd.concat([predictions_df, new_row], ignore_index=True)
                            current_nums.add(num)
                            added_count += 1
                            booster_applied = True
                    
                    # Also add 1 S40 number if not present
                    if added_count < 2:
                        for s40_num in self.S40_numbers:
                            if s40_num not in current_nums:
                                new_rank = len(slot_preds) + 1 + added_count
                                new_row = pd.DataFrame([{
                                    'date': slot_preds.iloc[0]['date'],
                                    'slot': slot_name,
                                    'rank': new_rank,
                                    'number': f"{int(s40_num):02d}"
                                }])
                                
                                predictions_df = pd.concat([predictions_df, new_row], ignore_index=True)
                                added_count += 1
                                booster_applied = True
                                break
                
                if booster_applied:
                    # Re-rank all predictions
                    predictions_df = predictions_df.sort_values(['slot', 'rank']).reset_index(drop=True)
                    predictions_df['rank'] = predictions_df.groupby('slot').cumcount() + 1
                    print("✓ Emergency booster applied - Added hot/S40 numbers")
                
        except Exception as e:
            print(f"Error in emergency booster: {e}")
        
        return predictions_df
    
    
    def print_clean_summary(self, predictions_df, target_date):
        """Print clean summary as per expected format"""
        print("\n" + "="*60)
        print(f"ULTIMATE PREDICTIONS FOR {target_date}")
        print("="*60)
        
        slot_stats = self.get_slot_roi_and_classification()
        top_scripts = self.get_top_scripts(n=3)
        
        for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
            slot_predictions = predictions_df[predictions_df['slot'] == slot_name]
            numbers_list = slot_predictions.sort_values('rank')['number'].tolist()
            numbers_str = ", ".join(numbers_list)
            
            classification = self.slot_classification.get(slot_name, "neutral")
            roi = self.slot_roi.get(slot_name, 0.0)
            
            print(f"\n{slot_name} ({classification}): {numbers_str}")
            print(f"[ROI: {roi:+.1f}%]")
        
        # Print hero scripts weights
        print("\n" + "="*60)
        print("HERO SCRIPTS WEIGHTS:")
        print("="*60)
        for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
            script_weights = []
            for script_data in top_scripts[slot_name]:
                script_weights.append(f"{script_data['script']}={script_data['weight']:.2f}")
            print(f"{slot_name}: {', '.join(script_weights)}")
        
        # Print weight performance tracker
        self.print_weight_performance_tracker()
        
        # Print feature status
        self.print_feature_status()
    
    def run_pnl_calculations(self):
        """Run PNL calculations and return clean summary"""
        try:
            from pnl_helper import PNLCalculator
            calculator = PNLCalculator()
            per_slot_data, day_total_data, cumulative_data, latest_day_breakdown = calculator.run(debug=False)
            
            # Print PNL verification
            self.print_pnl_verification(latest_day_breakdown)
            
            if day_total_data:
                print("\n" + "="*60)
                print("DAILY P&L SUMMARY:")
                print("="*60)
                for day in day_total_data[-5:]:  # Last 5 days only
                    profit = day['Total Profit (₹)']
                    roi = (profit / day['Total Stake (₹)'] * 100) if day['Total Stake (₹)'] > 0 else 0
                    print(f"{day['Date']}: Stake ₹{day['Total Stake (₹)']}, "
                          f"Return ₹{day['Total Return (₹)']}, "
                          f"Profit ₹{profit:+,.0f} [{roi:+.1f}%]")
            
            if cumulative_data:
                latest = cumulative_data[-1]
                print("\n" + "="*60)
                print("CUMULATIVE P&L:")
                print("="*60)
                print(f"Total Stake: ₹{latest['Cumulative Stake (₹)']:,.0f}")
                print(f"Total Return: ₹{latest['Cumulative Return (₹)']:,.0f}")
                print(f"Total Profit: ₹{latest['Cumulative Profit (₹)']:+,.0f}")
                roi = (latest['Cumulative Profit (₹)'] / latest['Cumulative Stake (₹)'] * 100) if latest['Cumulative Stake (₹)'] > 0 else 0
                print(f"ROI: {roi:+.2f}%")
            
            return per_slot_data, day_total_data, cumulative_data
            
        except Exception as e:
            print(f"Error running PNL helper: {e}")
            return [], [], []

# ========== FEATURE MANAGER CLASS ==========

class FeatureManager:
    def __init__(self):
        self.features = {
            "Dynamic Weights": {
                "enabled": True,
                "trials": 0,
                "max_trials": 5,
                "success_count": 0,
                "total_trials": 0,
                "success_rate": 0.0,
                "description": "Adaptive learning rate based on recent performance"
            },
            "Pattern Reinforcement (S40)": {
                "enabled": True,
                "trials": 0,
                "max_trials": 5,
                "success_count": 0,
                "total_trials": 0,
                "success_rate": 0.0,
                "description": "Give more weight to scripts that predict S40 numbers correctly"
            },
            "Cross-Slot Correlation": {
                "enabled": True,
                "trials": 0,
                "max_trials": 5,
                "success_count": 0,
                "total_trials": 0,
                "success_rate": 0.0,
                "description": "Enhance scr9 to consider same-day correlations between slots"
            },
            "Seasonal Patterns": {
                "enabled": True,
                "trials": 0,
                "max_trials": 5,
                "success_count": 0,
                "total_trials": 0,
                "success_rate": 0.0,
                "description": "Add day-of-week and month-end patterns to all scripts"
            },
            "Confidence-Based Merging": {
                "enabled": True,
                "trials": 0,
                "max_trials": 5,
                "success_count": 0,
                "total_trials": 0,
                "success_rate": 0.0,
                "description": "Give more weight to scripts with higher confidence scores"
            },
            "Bad Number Promotion": {
                "enabled": True,
                "trials": 0,
                "max_trials": 5,
                "success_count": 0,
                "total_trials": 0,
                "success_rate": 0.0,
                "description": "Promote outside numbers that hit repeatedly (NO DEMOTION)"
            }
        }
    
    def update_feature_performance(self, feature_name, success):
        """Update feature performance"""
        if feature_name in self.features:
            self.features[feature_name]["trials"] += 1
            self.features[feature_name]["total_trials"] += 1
            
            if success:
                self.features[feature_name]["success_count"] += 1
            
            # Calculate success rate
            if self.features[feature_name]["total_trials"] > 0:
                self.features[feature_name]["success_rate"] = (
                    self.features[feature_name]["success_count"] / 
                    self.features[feature_name]["total_trials"] * 100
                )
            
            # Auto-off logic
            if self.features[feature_name]["trials"] >= self.features[feature_name]["max_trials"]:
                if self.features[feature_name]["success_rate"] < 30:
                    self.features[feature_name]["enabled"] = False
                    print(f"⚠️  Feature '{feature_name}' disabled (Success rate: {self.features[feature_name]['success_rate']:.1f}%)")
    
    def get_feature_status(self):
        """Get current feature status"""
        return self.features

def main():
    predictor = UltimateAllPredictor()
    file_path = 'number prediction learn.xlsx'
    
    print("Loading data...")
    df = predictor.load_data(file_path)
    
    if df is not None and len(df) > 0:
        predictions, prediction_date, all_scripts_preds = predictor.generate_all_predictions(df, predictions_per_slot=50)
        
        wide_predictions, output_path = predictor.create_output_file(predictions, prediction_date, all_scripts_preds)
        
        print(f"\n✓ File saved: {output_path.relative_to(predictor.PROJECT_DIR)}")
        
        predictor.print_clean_summary(predictions, prediction_date)
        predictor.run_pnl_calculations()
        
    else:
        print("Failed to load data.")

if __name__ == "__main__":
    main()