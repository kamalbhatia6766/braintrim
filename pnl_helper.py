# pnl_helper.py - UPDATED VERSION

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import warnings
from collections import defaultdict

warnings.filterwarnings('ignore')

class PNLCalculator:
    def __init__(self):
        self.PROJECT_DIR = Path(__file__).resolve().parent
        self.PREDICTIONS_DIR = self.PROJECT_DIR / "predictions" / "ultimate_all"
        self.PNL_FILE = self.PROJECT_DIR / "pnl.xlsx"
        
        self.STAKE_PER_NUMBER = 10
        self.NUMBERS_PLAYED = 25
        self.DIRECT_PAYOUT = 900
        self.ANDAR_PAYOUT = 90
        self.BAHAR_PAYOUT = 90
        
        self.slot_names = {1: "FRBD", 2: "GZBD", 3: "GALI", 4: "DSWR"}
        self.slot_name_to_id = {name: sid for sid, name in self.slot_names.items()}
    
    def load_actual_results(self):
        try:
            df = pd.read_excel('number prediction learn.xlsx')
            
            if 'DATE' in df.columns:
                df['date'] = pd.to_datetime(df['DATE'])
            elif 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            else:
                return pd.DataFrame()
            
            result_cols = ['date', 'FRBD', 'GZBD', 'GALI', 'DSWR']
            available_cols = [col for col in result_cols if col in df.columns]
            
            if len(available_cols) < 2:
                return pd.DataFrame()
                
            return df[available_cols]
        except Exception as e:
            print(f"Error loading actual results: {e}")
            return pd.DataFrame()
    
    def extract_date_from_filename(self, filename):
        try:
            date_str = filename.stem.replace("ultimate_predictions_", "")
            return datetime.strptime(date_str, "%Y-%m-%d").date()
        except:
            return None
    
    def load_predictions_file(self, file_path):
        try:
            try:
                predictions_df = pd.read_excel(file_path, sheet_name='Predictions_Detailed_Merged')
            except:
                predictions_df = pd.read_excel(file_path, sheet_name='Predictions_Detailed')
            
            if predictions_df['slot'].dtype in [np.int64, np.int32, int]:
                predictions_df['slot'] = predictions_df['slot'].apply(
                    lambda x: self.slot_names.get(x, str(x))
                )
            
            return predictions_df
        except Exception as e:
            print(f"Error loading predictions file {file_path}: {e}")
            return None
    
    def get_andar_bahar_candidates(self, top_numbers):
        if not top_numbers or len(top_numbers) == 0:
            return set(), set()
        
        first_num = top_numbers[0]
        if isinstance(first_num, str):
            try:
                first_num = int(first_num)
            except:
                return set(), set()
        
        tens = first_num // 10
        ones = first_num % 10
        
        return {tens}, {ones}
    
    def calculate_pnl_for_slot(self, date_str, slot_name, actual_number, predictions_df):
        slot_preds = predictions_df[predictions_df['slot'] == slot_name]
        
        if slot_preds.empty:
            return None
        
        top_numbers = []
        for num in slot_preds.sort_values('rank').head(self.NUMBERS_PLAYED)['number'].tolist():
            try:
                if isinstance(num, str):
                    num = int(num)
                top_numbers.append(int(num))
            except:
                continue
        
        andar_candidates, bahar_candidates = self.get_andar_bahar_candidates(top_numbers)
        
        if pd.isna(actual_number) or str(actual_number).upper() == 'XX':
            return None
        
        try:
            actual_int = int(actual_number)
        except:
            return None
        
        direct_hit = actual_int in top_numbers
        actual_tens = actual_int // 10
        actual_ones = actual_int % 10
        andar_hit = actual_tens in andar_candidates
        bahar_hit = actual_ones in bahar_candidates
        
        stake = self.NUMBERS_PLAYED * self.STAKE_PER_NUMBER
        return_amount = 0
        if direct_hit:
            return_amount += self.DIRECT_PAYOUT
        if andar_hit:
            return_amount += self.ANDAR_PAYOUT
        if bahar_hit:
            return_amount += self.BAHAR_PAYOUT
        
        profit = return_amount - stake
        
        return {
            'Date': date_str,
            'Slot': slot_name.lower(),
            'Stake (₹)': stake,
            'Total Numbers': self.NUMBERS_PLAYED,
            'Actual': actual_int,
            'Direct Hits': 1 if direct_hit else 0,
            'Andar Hits': 1 if andar_hit else 0,
            'Bahar Hits': 1 if bahar_hit else 0,
            'Return (₹)': return_amount,
            'Profit (₹)': profit,
            'Top Numbers': top_numbers[:25],
            'Andar Candidates': list(andar_candidates),
            'Bahar Candidates': list(bahar_candidates),
            'Actual Tens': actual_tens,
            'Actual Ones': actual_ones
        }
    
    def get_detailed_breakdown_for_day(self, date_str, actual_for_date, predictions_df):
        detailed_breakdown = []
        
        for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
            if slot_name not in actual_for_date.columns:
                continue
            
            actual_number = actual_for_date[slot_name].iloc[0]
            
            if pd.isna(actual_number) or str(actual_number).upper() == 'XX':
                continue
            
            pnl_row = self.calculate_pnl_for_slot(date_str, slot_name, actual_number, predictions_df)
            
            if pnl_row:
                detailed_breakdown.append(pnl_row)
        
        return detailed_breakdown
    
    def process_all_predictions(self):
        actual_results = self.load_actual_results()
        
        if actual_results.empty:
            return [], [], [], []
        
        prediction_files = list(self.PREDICTIONS_DIR.glob("ultimate_predictions_*.xlsx"))
        
        if not prediction_files:
            return [], [], [], []
        
        prediction_files.sort()
        
        all_per_slot_rows = []
        day_totals = []
        cumulative_data = []
        latest_day_breakdown = []
        
        cumulative_stake = 0
        cumulative_return = 0
        
        latest_date = None
        
        for pred_file in prediction_files:
            date_obj = self.extract_date_from_filename(pred_file)
            if not date_obj:
                continue
            
            if date_obj not in actual_results['date'].dt.date.values:
                continue
            
            predictions_df = self.load_predictions_file(pred_file)
            if predictions_df is None:
                continue
            
            date_str = date_obj.strftime('%Y-%m-%d')
            actual_for_date = actual_results[actual_results['date'].dt.date == date_obj]
            
            if actual_for_date.empty:
                continue
            
            per_slot_rows = []
            day_stake = 0
            day_return = 0
            
            for slot_name in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
                if slot_name not in actual_for_date.columns:
                    continue
                
                actual_number = actual_for_date[slot_name].iloc[0]
                
                if pd.isna(actual_number) or str(actual_number).upper() == 'XX':
                    continue
                
                pnl_row = self.calculate_pnl_for_slot(date_str, slot_name, actual_number, predictions_df)
                
                if pnl_row:
                    per_slot_rows.append(pnl_row)
                    day_stake += pnl_row['Stake (₹)']
                    day_return += pnl_row['Return (₹)']
            
            if not per_slot_rows:
                continue
            
            all_per_slot_rows.extend(per_slot_rows)
            
            day_profit = day_return - day_stake
            day_totals.append({
                'Date': date_str,
                'Total Stake (₹)': day_stake,
                'Total Return (₹)': day_return,
                'Total Profit (₹)': day_profit
            })
            
            cumulative_stake += day_stake
            cumulative_return += day_return
            cumulative_profit = cumulative_return - cumulative_stake
            
            cumulative_data.append({
                'Date': date_str,
                'Cumulative Stake (₹)': cumulative_stake,
                'Cumulative Return (₹)': cumulative_return,
                'Cumulative Profit (₹)': cumulative_profit
            })
            
            # Store latest day breakdown
            latest_date = date_obj
            latest_day_breakdown = self.get_detailed_breakdown_for_day(date_str, actual_for_date, predictions_df)
        
        return all_per_slot_rows, day_totals, cumulative_data, latest_day_breakdown
    
    def save_pnl_to_excel(self, per_slot_data, day_total_data, cumulative_data):
        try:
            per_slot_df = pd.DataFrame(per_slot_data)
            day_total_df = pd.DataFrame(day_total_data)
            cumulative_df = pd.DataFrame(cumulative_data)
            
            with pd.ExcelWriter(self.PNL_FILE, engine='openpyxl') as writer:
                per_slot_df.to_excel(writer, sheet_name='Per-Slot P&L', index=False)
                day_total_df.to_excel(writer, sheet_name='Day Total P&L', index=False)
                cumulative_df.to_excel(writer, sheet_name='Cumulative P&L', index=False)
            
            return True
        except Exception as e:
            print(f"Error saving P&L to Excel: {e}")
            return False
    
    def run(self, debug=False):
        per_slot_data, day_total_data, cumulative_data, latest_day_breakdown = self.process_all_predictions()
        
        if not per_slot_data:
            return [], [], [], []
        
        self.save_pnl_to_excel(per_slot_data, day_total_data, cumulative_data)
        
        return per_slot_data, day_total_data, cumulative_data, latest_day_breakdown

def main():
    calculator = PNLCalculator()
    calculator.run()

if __name__ == "__main__":
    main()