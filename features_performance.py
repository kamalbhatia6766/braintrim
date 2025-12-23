# features_performance.py - SUPER COMPACT VERSION

import pandas as pd
import json
from pathlib import Path

class CompactPerformanceTracker:
    def __init__(self):
        self.PROJECT_DIR = Path(__file__).resolve().parent
        self.WEIGHTS_FILE = self.PROJECT_DIR / "model_weights.json"
        self.PNL_FILE = self.PROJECT_DIR / "pnl.xlsx"
        self.OUTPUT_FILE = self.PROJECT_DIR / "features_performance.csv"
    
    def generate_summary(self):
        """Generate ultra-compact summary"""
        try:
            # Load P&L data
            pnl_df = pd.read_excel(self.PNL_FILE, sheet_name='Day Total P&L')
            
            # Load weights
            with open(self.WEIGHTS_FILE, 'r') as f:
                weights_data = json.load(f)
            
            # Create minimal summary
            summary = []
            
            # Last 5 days performance
            last_5_days = pnl_df.tail(5)
            for _, row in last_5_days.iterrows():
                summary.append({
                    'Type': 'DAILY',
                    'Date': str(row['Date']),
                    'Stake': int(row['Total Stake (₹)']),
                    'Return': int(row['Total Return (₹)']),
                    'Profit': int(row['Total Profit (₹)']),
                    'ROI': f"{row['Total Profit (₹)']/row['Total Stake (₹)']*100:.1f}%" if row['Total Stake (₹)'] > 0 else "0%"
                })
            
            # Current top weights
            weights = weights_data.get('weights', {})
            slots = ['FRBD', 'GZBD', 'GALI', 'DSWR']
            
            for slot in slots:
                slot_weights = []
                for script in ['scr1', 'scr2', 'scr3', 'scr4', 'scr6', 'scr7', 'scr8', 'scr9', 'scr10']:
                    model_id = f"{script}_{slot}"
                    if model_id in weights:
                        w = weights[model_id].get('weight', 0.3)
                        hits = weights[model_id].get('total_hits', 0)
                        attempts = weights[model_id].get('total_attempts', 1)
                        acc = (hits / attempts * 100) if attempts > 0 else 0
                        slot_weights.append((script, w, acc))
                
                # Top 2 only
                slot_weights.sort(key=lambda x: x[1], reverse=True)
                for script, weight, acc in slot_weights[:2]:
                    summary.append({
                        'Type': 'WEIGHT',
                        'Slot': slot,
                        'Script': script,
                        'Weight': f"{weight:.3f}",
                        'Accuracy': f"{acc:.1f}%"
                    })
            
            # Overall stats
            total_stake = pnl_df['Total Stake (₹)'].sum()
            total_return = pnl_df['Total Return (₹)'].sum()
            total_profit = total_return - total_stake
            overall_roi = (total_profit / total_stake * 100) if total_stake > 0 else 0
            
            summary.append({
                'Type': 'OVERALL',
                'Metric': 'Total Profit',
                'Value': f"₹{total_profit:+,.0f}",
                'ROI': f"{overall_roi:+.1f}%"
            })
            
            # Save
            df = pd.DataFrame(summary)
            df.to_csv(self.OUTPUT_FILE, index=False)
            
            print(f"✓ Compact summary saved: {self.OUTPUT_FILE.stat().st_size} bytes")
            
            # Print summary
            print("\n" + "="*60)
            print("COMPACT PERFORMANCE SUMMARY")
            print("="*60)
            
            print(f"\nOverall: Profit ₹{total_profit:+,.0f} (ROI: {overall_roi:+.1f}%)")
            
            print("\nRecent Days:")
            for entry in summary[:5]:
                if entry['Type'] == 'DAILY':
                    print(f"  {entry['Date']}: Profit ₹{entry['Profit']:+,.0f} ({entry['ROI']})")
            
            return True
            
        except Exception as e:
            print(f"Error generating summary: {e}")
            return False

# Run it
if __name__ == "__main__":
    tracker = CompactPerformanceTracker()
    tracker.generate_summary()