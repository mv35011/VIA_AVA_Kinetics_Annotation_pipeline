import random
import itertools
from typing import List, Dict
from collections import defaultdict


class AssignmentGenerator:
    def __init__(self):
        pass

    def generate_pairwise_assignments(
            self,
            clip_ids: List[str],
            annotators: List[str]
    ) -> Dict[str, List[str]]:
        """
        Assigns exactly 2 annotators to every clip.
        Rotates through all unique pairings to balance workload.
        """
        if len(annotators) < 2:
            raise ValueError("❌ Pairwise strategy requires at least 2 annotators.")

        # 1. Generate all unique combinations (pairs)
        # e.g. [A,B,C] -> [(A,B), (A,C), (B,C)]
        possible_pairs = list(itertools.combinations(annotators, 2))

        # Shuffle pairs to ensure random distribution if clip count is low
        random.shuffle(possible_pairs)

        # 2. Assign Clips
        user_assignments = defaultdict(list)
        clip_pair_map = {}  # Helper for debugging

        print(
            f"⚖️ Distributing {len(clip_ids)} clips across {len(annotators)} annotators using {len(possible_pairs)} unique pairings.")

        for i, clip_id in enumerate(clip_ids):
            # Round-robin selection of pairs
            pair_idx = i % len(possible_pairs)
            user1, user2 = possible_pairs[pair_idx]

            # Assign
            user_assignments[user1].append(clip_id)
            user_assignments[user2].append(clip_id)

            clip_pair_map[clip_id] = [user1, user2]

        # 3. Log Stats
        print("\n📊 Workload Stats:")
        for user, tasks in user_assignments.items():
            print(f"   - {user}: {len(tasks)} clips")

        return dict(user_assignments)