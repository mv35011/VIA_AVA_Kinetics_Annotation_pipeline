# tools/config.py

# -----------------------------------------------------------------------------
# INDUSTRIAL ACTION RECOGNITION TAXONOMY (8-LAYER)
# -----------------------------------------------------------------------------
# This dictionary must be imported by:
# 1. work_package_builder.py (to create VIA projects)
# 2. generate_dataset_csv.py (to map IDs for training)
# 3. qc_calculator.py (to compare attributes)

VIA_ATTRIBUTES = {
    '1': dict(aname='walking_behavior', type=2, options={
        '0': 'normal_walk',
        '1': 'fast_walk',
        '2': 'slow_walk',
        '3': 'standing_still',
        '4': 'jogging',
        '5': 'window_shopping'
    }, default_option_id="", anchor_id='FILE1_Z0_XY1'),

    '2': dict(aname='phone_usage', type=2, options={
        '0': 'no_phone',
        '1': 'talking_phone',
        '2': 'texting',
        '3': 'taking_photo',
        '4': 'listening_music'
    }, default_option_id="", anchor_id='FILE1_Z0_XY1'),

    '3': dict(aname='social_interaction', type=2, options={
        '0': 'alone',
        '1': 'talking_companion',
        '2': 'group_walking',
        '3': 'greeting_someone',
        '4': 'asking_directions',
        '5': 'avoiding_crowd'
    }, default_option_id="", anchor_id='FILE1_Z0_XY1'),

    '4': dict(aname='carrying_items', type=2, options={
        '0': 'empty_hands',
        '1': 'shopping_bags',
        '2': 'backpack',
        '3': 'briefcase_bag',
        '4': 'umbrella',
        '5': 'food_drink',
        '6': 'multiple_items'
    }, default_option_id="", anchor_id='FILE1_Z0_XY1'),

    '5': dict(aname='street_behavior', type=2, options={
        '0': 'sidewalk_walking',
        '1': 'crossing_street',
        '2': 'waiting_signal',
        '3': 'looking_around',
        '4': 'checking_map',
        '5': 'entering_building',
        '6': 'exiting_building'
    }, default_option_id="", anchor_id='FILE1_Z0_XY1'),

    '6': dict(aname='posture_gesture', type=2, options={
        '0': 'upright_normal',
        '1': 'looking_down',
        '2': 'looking_up',
        '3': 'hands_in_pockets',
        '4': 'arms_crossed',
        '5': 'pointing_gesture',
        '6': 'bowing_gesture'
    }, default_option_id="", anchor_id='FILE1_Z0_XY1'),

    '7': dict(aname='clothing_style', type=2, options={
        '0': 'business_attire',
        '1': 'casual_wear',
        '2': 'tourist_style',
        '3': 'school_uniform',
        '4': 'sports_wear',
        '5': 'traditional_wear'
    }, default_option_id="", anchor_id='FILE1_Z0_XY1'),

    '8': dict(aname='time_context', type=2, options={
        '0': 'rush_hour',
        '1': 'leisure_time',
        '2': 'shopping_time',
        '3': 'tourist_hours',
        '4': 'lunch_break',
        '5': 'evening_stroll'
    }, default_option_id="", anchor_id='FILE1_Z0_XY1')
}

# Helper to verify class counts
def print_taxonomy_stats():
    total_classes = 0
    print(f"{'Layer Name':<20} | {'Options'}")
    print("-" * 30)
    for k, v in VIA_ATTRIBUTES.items():
        count = len(v['options'])
        total_classes += count
        print(f"{v['aname']:<20} | {count}")
    print("-" * 30)
    print(f"Total Unique Atomic Actions: {total_classes}")

if __name__ == "__main__":
    print_taxonomy_stats()