#!/usr/bin/env python3
"""
RFdiffusion Design Analyzer - CORRECTED VERSION
Works with RFdiffusion output where both target and binder are in same file
"""

import os
import sys
from pathlib import Path
import numpy as np
import json

try:
    from Bio import PDB
except ImportError:
    print("ERROR: BioPython not installed")
    print("Install with: pip install biopython --break-system-packages")
    sys.exit(1)


class RFdiffusionAnalyzer:
    """Analyze RFdiffusion designs with both target and binder in same file"""
    
    def __init__(self, target_start_res, target_end_res, hotspot_offsets):
        """
        Initialize analyzer
        
        Args:
            target_start_res: Original target start residue (e.g., 490)
            target_end_res: Original target end residue (e.g., 570)
            hotspot_offsets: List of hotspot positions RELATIVE to target_start
                           e.g., if hotspot is 504 and target starts at 490,
                           offset is 504-490=14
        """
        self.target_start_res = target_start_res
        self.target_end_res = target_end_res
        self.target_length = target_end_res - target_start_res + 1
        self.hotspot_offsets = hotspot_offsets
        self.parser = PDB.PDBParser(QUIET=True)
        
        print(f"Analyzer initialized:")
        print(f"  Target region: {target_start_res}-{target_end_res} ({self.target_length} residues)")
        print(f"  Hotspot offsets: {hotspot_offsets}")
    
    def identify_chains(self, structure):
        """
        Identify which chain is target and which is binder
        
        Returns: (target_chain, binder_chain, target_renumber_offset)
        """
        chains = list(structure[0].get_chains())
        if len(chains) < 2:
            return None, None, None
        
        # Count residues in each chain
        chain_info = []
        for chain in chains:
            residues = list(chain.get_residues())
            if len(residues) > 0:
                first_res = residues[0].id[1]
                last_res = residues[-1].id[1]
                chain_info.append({
                    'chain': chain,
                    'id': chain.id,
                    'num_res': len(residues),
                    'first_res': first_res,
                    'last_res': last_res
                })
        
        # Target chain should have exactly self.target_length residues
        # or very close to it (within 2 residues)
        target_chain = None
        binder_chain = None
        offset = None
        
        for info in chain_info:
            if abs(info['num_res'] - self.target_length) <= 2:
                # This is likely the target chain
                target_chain = info['chain']
                # Calculate renumbering offset
                offset = info['first_res'] - self.target_start_res
            else:
                # This is likely the binder
                binder_chain = info['chain']
        
        return target_chain, binder_chain, offset
    
    def get_hotspot_coords(self, target_chain, renumber_offset):
        """
        Extract hotspot coordinates from target chain
        
        Args:
            target_chain: Bio.PDB chain object
            renumber_offset: Offset to apply to original residue numbers
                           (design_file_resnum = original_resnum + offset)
        
        Returns: dict mapping original hotspot numbers to coordinates
        """
        coords = {}
        
        for hotspot_offset in self.hotspot_offsets:
            # Original hotspot residue number
            original_hotspot = self.target_start_res + hotspot_offset
            
            # Residue number in design file
            design_hotspot = original_hotspot + renumber_offset
            
            # Find this residue in the chain
            for residue in target_chain:
                if residue.id[1] == design_hotspot:
                    if 'CA' in residue:
                        coords[original_hotspot] = residue['CA'].coord
                        break
        
        return coords
    
    def analyze_design(self, design_pdb):
        """
        Analyze a single design
        
        Returns dict with metrics
        """
        try:
            structure = self.parser.get_structure('design', design_pdb)
            
            # Identify target and binder chains
            target_chain, binder_chain, offset = self.identify_chains(structure)
            
            if target_chain is None or binder_chain is None:
                return None
            
            # Get hotspot coordinates from target chain (same file!)
            hotspot_coords = self.get_hotspot_coords(target_chain, offset)
            
            if len(hotspot_coords) == 0:
                return None
            
            # Analyze binder
            num_residues = len(list(binder_chain.get_residues()))
            rg = self._calc_radius_gyration(binder_chain)
            
            # Check hotspot contacts
            hotspot_contacts, min_dist, avg_dist = self._check_hotspot_contacts(
                binder_chain, hotspot_coords
            )
            
            # Count interchain clashes (exhaustive, deterministic)
            clash_count = self._count_interchain_clashes(target_chain, binder_chain)
            
            # Calculate quality score
            quality_score = self._calculate_quality_score(
                hotspot_contacts, min_dist, rg, clash_count, num_residues
            )
            
            return {
                'file': str(design_pdb),
                'num_residues': num_residues,
                'radius_gyration': float(rg),
                'hotspot_contacts': hotspot_contacts,
                'min_hotspot_dist': float(min_dist),
                'avg_hotspot_dist': float(avg_dist),
                'has_clashes': bool(clash_count),
                'clashes': clash_count,
                'quality_score': float(quality_score),
                'target_chain': target_chain.id,
                'binder_chain': binder_chain.id,
                'hotspots_found': len(hotspot_coords)
            }
        
        except Exception as e:
            print(f"Error analyzing {design_pdb}: {e}")
            return None
    
    def _calc_radius_gyration(self, chain):
        """Calculate radius of gyration"""
        coords = []
        for residue in chain:
            if 'CA' in residue:
                coords.append(residue['CA'].coord)
        
        if len(coords) < 3:
            return 999.0
        
        coords = np.array(coords)
        center = coords.mean(axis=0)
        rg = np.sqrt(np.mean(np.sum((coords - center)**2, axis=1)))
        return rg
    
    def _check_hotspot_contacts(self, binder_chain, hotspot_coords, contact_dist=8.0):
        """
        Check how many hotspots are contacted by binder
        """
        # Get all binder heavy atom coords
        binder_coords = []
        for residue in binder_chain:
            for atom in residue:
                binder_coords.append(atom.coord)
        
        if len(binder_coords) == 0:
            return 0, 999.0, 999.0
        
        binder_coords = np.array(binder_coords)
        
        # Check each hotspot
        contacted = 0
        min_dist = 999.0
        dists_to_contacted = []
        
        for hotspot_num, hotspot_coord in hotspot_coords.items():
            # Calculate distances from all binder atoms to this hotspot
            distances = np.linalg.norm(binder_coords - hotspot_coord, axis=1)
            min_dist_to_hotspot = distances.min()
            
            if min_dist_to_hotspot < min_dist:
                min_dist = min_dist_to_hotspot
            
            if min_dist_to_hotspot < contact_dist:
                contacted += 1
                dists_to_contacted.append(min_dist_to_hotspot)
        
        avg_dist = np.mean(dists_to_contacted) if dists_to_contacted else 999.0
        
        return contacted, min_dist, avg_dist
    
    def _count_interchain_clashes(self, target_chain, binder_chain, clash_dist=2.0):
        """Exhaustive, deterministic count of binder<->target heavy-atom clashes (<clash_dist Å).

        Replaces the old random-sample heuristic. Uses a KD-tree so it is O(N) and
        reproducible. Interchain only — atoms from different chains closer than ~2 Å are
        unambiguous clashes (no bonded-pair confusion).
        """
        from Bio.PDB import NeighborSearch
        t_atoms = [a for a in target_chain.get_atoms() if a.element != "H"]
        if not t_atoms:
            return 0
        ns = NeighborSearch(t_atoms)
        clashes = 0
        for a in binder_chain.get_atoms():
            if a.element == "H":
                continue
            clashes += len(ns.search(a.coord, clash_dist))
        return clashes
    
    def _calculate_quality_score(self, hotspot_contacts, min_dist, rg, clash_count, num_residues):
        """Calculate overall quality score"""
        score = 0.0
        
        # Hotspot contacts (most important)
        score += hotspot_contacts * 10
        
        # Proximity to hotspots
        score -= min_dist / 2
        
        # Compactness
        score -= rg / 5
        
        # Interchain clashes: reward clean interfaces, penalize by count
        score += 20 if clash_count == 0 else -min(clash_count, 40) * 0.5
        
        # Optimal size bonus
        if 60 <= num_residues <= 70:
            score += 10
        elif 50 <= num_residues <= 80:
            score += 5
        
        return score


def analyze_directory(analyzer, pilot_dir, pilot_name):
    """Analyze all designs in a directory"""
    print(f"\n{'='*60}")
    print(f"Analyzing {pilot_name}")
    print(f"{'='*60}")
    
    pilot_path = Path(pilot_dir)
    if not pilot_path.exists():
        print(f"ERROR: Directory not found: {pilot_dir}")
        return []
    
    pdb_files = sorted(list(pilot_path.glob("*.pdb")))
    print(f"Found {len(pdb_files)} PDB files")
    
    if len(pdb_files) == 0:
        return []
    
    results = []
    for i, pdb_file in enumerate(pdb_files):
        if i % 50 == 0:
            print(f"  Analyzing design {i+1}/{len(pdb_files)}...")
        
        metrics = analyzer.analyze_design(str(pdb_file))
        if metrics:
            results.append(metrics)
    
    print(f"Successfully analyzed {len(results)} designs")
    
    # Sort by quality score
    results.sort(key=lambda x: x['quality_score'], reverse=True)
    
    return results


def print_top_designs(results, pilot_name, top_n=20):
    """Print summary of top designs"""
    print(f"\n{'='*60}")
    print(f"TOP {top_n} DESIGNS: {pilot_name}")
    print(f"{'='*60}\n")
    
    print(f"{'Rank':<6} {'Score':<8} {'Contacts':<10} {'MinDist':<10} {'Rg':<8} {'Size':<6} {'Clash':<7} {'File'}")
    print("-" * 100)
    
    for i, design in enumerate(results[:top_n]):
        rank = i + 1
        score = design['quality_score']
        contacts = design['hotspot_contacts']
        min_dist = design['min_hotspot_dist']
        rg = design['radius_gyration']
        size = design['num_residues']
        clash = design.get('clashes', 0)
        filename = Path(design['file']).name
        
        print(f"{rank:<6} {score:<8.2f} {contacts:<10} {min_dist:<10.2f} {rg:<8.2f} {size:<6} {clash:<7} {filename}")


def main():
    """Main analysis workflow"""
    print("\n" + "="*60)
    print("RFdiffusion Design Analyzer - CORRECTED")
    print("="*60 + "\n")
    
    # CONFIGURATION - UPDATE THESE FOR YOUR SETUP
    TARGET_START_RES = 490  # Original target start residue
    TARGET_END_RES = 570    # Original target end residue
    
    # Hotspot residues as OFFSETS from target start
    # E.g., hotspot 504 with target starting at 490 = offset 14
    HOTSPOT_RESIDUES = [504, 505, 530, 533, 557]
    HOTSPOT_OFFSETS = [h - TARGET_START_RES for h in HOTSPOT_RESIDUES]
    
    PILOT_DIRS = {
        'Prod_binders': '/mnt/hpc-scratch/hpc-bioinf/yadi/SANDBOX_OUTPUT/rfdiffusion_output_prod/prod',
        'Prod_proven': '/mnt/hpc-scratch/hpc-bioinf/yadi/SANDBOX_OUTPUT/rfdiffusion_output_prod/proven',
        'Beta_model': '/mnt/hpc-scratch/hpc-bioinf/yadi/SANDBOX_OUTPUT/rfdiffusion_output_prod/beta_model',
        'Range_01': '/mnt/hpc-scratch/hpc-bioinf/yadi/SANDBOX_OUTPUT/rfdiffusion_output_prod/range01',
        'Range_02': '/mnt/hpc-scratch/hpc-bioinf/yadi/SANDBOX_OUTPUT/rfdiffusion_output_prod/range02'
        
    }
    print(f"Configuration:")
    print(f"  Target region: {TARGET_START_RES}-{TARGET_END_RES}")
    print(f"  Hotspot residues: {HOTSPOT_RESIDUES}")
    print(f"  Hotspot offsets: {HOTSPOT_OFFSETS}")
    print()
    
    # Initialize analyzer
    analyzer = RFdiffusionAnalyzer(TARGET_START_RES, TARGET_END_RES, HOTSPOT_OFFSETS)
    
    # Analyze each pilot
    all_results = {}
    
    for pilot_name, pilot_dir in PILOT_DIRS.items():
        results = analyze_directory(analyzer, pilot_dir, pilot_name)
        all_results[pilot_name] = results
        
        if results:
            print_top_designs(results, pilot_name, top_n=20)
    
    # Summary comparison
    print("\n" + "="*60)
    print("SUMMARY COMPARISON")
    print("="*60 + "\n")
    
    for pilot_name, results in all_results.items():
        if results:
            avg_score = np.mean([r['quality_score'] for r in results])
            avg_contacts = np.mean([r['hotspot_contacts'] for r in results])
            avg_size = np.mean([r['num_residues'] for r in results])
            
            print(f"{pilot_name}:")
            print(f"  Total designs: {len(results)}")
            print(f"  Avg quality score: {avg_score:.2f}")
            print(f"  Avg hotspot contacts: {avg_contacts:.2f}")
            print(f"  Avg binder size: {avg_size:.1f} residues")
            print(f"  Best score: {results[0]['quality_score']:.2f}")
            print()
    
    # Save results
    print("\nSaving results...")
    
    # Convert numpy types for JSON
    def convert_types(obj):
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        return obj
    
    results_native = convert_types(all_results)
    
    with open('pilot_analysis_results_CORRECTED.json', 'w') as f:
        json.dump(results_native, f, indent=2)
    
    print("✓ Results saved to: pilot_analysis_results_CORRECTED.json")
    
    # Recommendation
    print("\n" + "="*60)
    print("RECOMMENDATION")
    print("="*60 + "\n")
    
    best_pilot = max(all_results.items(),
                     key=lambda x: x[1][0]['quality_score'] if x[1] else -999)
    
    if best_pilot[1]:
        print(f"Best performing pilot: {best_pilot[0]}")
        print(f"Top score: {best_pilot[1][0]['quality_score']:.2f}")
        print(f"Top contacts: {best_pilot[1][0]['hotspot_contacts']}")
        
        avg_contacts = np.mean([r['hotspot_contacts'] for r in best_pilot[1]])
        
        if avg_contacts >= 3:
            print(f"\n✅ EXCELLENT! Average {avg_contacts:.1f} hotspot contacts")
            print(f"Recommendation: Scale up {best_pilot[0]} to 10,000+ designs for production")
        elif avg_contacts >= 2:
            print(f"\n⚠️  GOOD! Average {avg_contacts:.1f} hotspot contacts")
            print(f"Recommendation: Scale up with minor parameter adjustments")
        else:
            print(f"\n❌ Needs improvement. Average {avg_contacts:.1f} hotspot contacts")
            print(f"Recommendation: Adjust hotspots or parameters before scaling")


if __name__ == "__main__":
    main()