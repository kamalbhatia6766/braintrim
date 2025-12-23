import json

weights_file = "model_weights.json"

# Create fresh weights
fresh_weights = {}
for script in ['scr1', 'scr2', 'scr3', 'scr4', 'scr6', 'scr7', 'scr8', 'scr9', 'scr10']:
    for slot in ['FRBD', 'GZBD', 'GALI', 'DSWR']:
        model_id = f"{script}_{slot}"
        fresh_weights[model_id] = {
            'weight': 0.3,
            'overall_accuracy': 0.0,
            'total_hits': 0,
            'total_attempts': 0,
            'weight_history': [0.3],
            'performance_history': [],
            'last_updated': '2025-12-03'
        }

# Save
with open(weights_file, 'w') as f:
    json.dump({'weights': fresh_weights, 'processed_dates': []}, f, indent=2)

print("✓ Weights reset to default")