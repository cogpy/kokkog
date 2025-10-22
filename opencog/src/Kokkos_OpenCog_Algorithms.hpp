//@HEADER
// ************************************************************************
//
//                        Kokkos v. 4.7.99
//       Copyright (2024) National Technology & Engineering
//               Solutions of Sandia, LLC (NTESS).
//
// Under the terms of Contract DE-NA0003525 with NTESS,
// the U.S. Government retains certain rights in this software.
//
// Part of Kokkos, under the Apache License v2.0 with LLVM Exceptions.
// See https://kokkos.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//@HEADER

#ifndef KOKKOS_OPENCOG_ALGORITHMS_HPP
#define KOKKOS_OPENCOG_ALGORITHMS_HPP

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include "Kokkos_OpenCog_Core.hpp"
#include "Kokkos_OpenCog_Memory.hpp"

namespace Kokkos {
namespace OpenCog {
namespace Algorithms {

/// \file Kokkos_OpenCog_Algorithms.hpp
/// \brief Parallel algorithms for cognitive computing using Kokkos
///
/// This file provides parallel implementations of cognitive computing algorithms
/// including pattern matching, inference, and evolutionary optimization.

/// \class PatternMatcher  
/// \brief High-performance parallel pattern matching for cognitive computing
///
/// Implements parallel pattern matching algorithms for finding relationships
/// and patterns within the AtomSpace using Kokkos execution policies.
template<class ExecutionSpace = Kokkos::DefaultExecutionSpace>
class PatternMatcher {
public:
  using execution_space = ExecutionSpace;
  using memory_space = typename ExecutionSpace::memory_space;
  using atom_type = typename AtomSpace<ExecutionSpace>::Atom;
  
  /// Pattern match result
  struct MatchResult {
    int atom_index;
    double confidence;
    bool valid;
    
    KOKKOS_INLINE_FUNCTION
    MatchResult() : atom_index(-1), confidence(0.0), valid(false) {}
    
    KOKKOS_INLINE_FUNCTION
    MatchResult(int idx, double conf) 
      : atom_index(idx), confidence(conf), valid(true) {}
  };

private:
  using result_view_type = Kokkos::View<MatchResult*, memory_space>;
  
public:
  /// Find atoms matching a specific pattern in parallel
  template<class AtomSpaceType, class PatternFunc>
  result_view_type find_matching_atoms(const AtomSpaceType& atomspace, 
                                       PatternFunc pattern_func,
                                       double min_confidence = 0.5) const {
    const auto& atoms = atomspace.get_atoms_view();
    const int num_atoms = atomspace.size();
    
    result_view_type results("pattern_match_results", num_atoms);
    
    Kokkos::parallel_for("PatternMatcher::find_matching",
      Kokkos::RangePolicy<execution_space>(0, num_atoms),
      KOKKOS_LAMBDA(const int i) {
        const atom_type& atom = atoms(i);
        
        if (pattern_func(atom)) {
          double confidence = atom.confidence;
          if (confidence >= min_confidence) {
            results(i) = MatchResult(i, confidence);
          } else {
            results(i) = MatchResult();
          }
        } else {
          results(i) = MatchResult();
        }
      });
    
    return results;
  }
  
  /// Find similar atoms using parallel similarity computation
  template<class AtomSpaceType>
  result_view_type find_similar_atoms(const AtomSpaceType& atomspace,
                                      const atom_type& target_atom,
                                      double similarity_threshold = 0.8) const {
    const auto& atoms = atomspace.get_atoms_view();
    const int num_atoms = atomspace.size();
    
    result_view_type results("similarity_results", num_atoms);
    
    Kokkos::parallel_for("PatternMatcher::find_similar",
      Kokkos::RangePolicy<execution_space>(0, num_atoms),
      KOKKOS_LAMBDA(const int i) {
        const atom_type& atom = atoms(i);
        
        double similarity = compute_similarity(atom, target_atom);
        if (similarity >= similarity_threshold) {
          results(i) = MatchResult(i, similarity);
        } else {
          results(i) = MatchResult();
        }
      });
    
    return results;
  }

private:
  /// Compute similarity between two atoms
  KOKKOS_INLINE_FUNCTION
  double compute_similarity(const atom_type& a1, const atom_type& a2) const {
    if (a1.type != a2.type) return 0.0;
    
    // Simple similarity based on truth values
    double strength_diff = Kokkos::abs(a1.strength - a2.strength);
    double confidence_diff = Kokkos::abs(a1.confidence - a2.confidence);
    
    return 1.0 - 0.5 * (strength_diff + confidence_diff);
  }
};

/// \class EvolutionaryOptimizer
/// \brief Parallel evolutionary optimization for cognitive parameters
///
/// Implements MOSES-like evolutionary algorithms using Kokkos parallelization
/// for optimizing cognitive system parameters and structures.
template<class ExecutionSpace = Kokkos::DefaultExecutionSpace>
class EvolutionaryOptimizer {
public:
  using execution_space = ExecutionSpace;
  using memory_space = typename ExecutionSpace::memory_space;
  using random_pool_type = Kokkos::Random_XorShift64_Pool<execution_space>;
  
  /// Individual in the population
  struct Individual {
    Kokkos::View<double*, memory_space> genome;
    double fitness;
    
    KOKKOS_INLINE_FUNCTION
    Individual() : fitness(0.0) {}
  };

private:
  using population_view_type = Kokkos::View<Individual*, memory_space>;
  random_pool_type rand_pool_;
  int population_size_;
  int genome_size_;
  
public:
  /// Constructor
  EvolutionaryOptimizer(int pop_size = 100, int genome_size = 50, 
                       unsigned int seed = 12345)
    : rand_pool_(seed), population_size_(pop_size), genome_size_(genome_size) {
  }
  
  /// Initialize population
  population_view_type initialize_population() const {
    population_view_type population("population", population_size_);
    
    Kokkos::parallel_for("EvolutionaryOptimizer::init_population",
      Kokkos::RangePolicy<execution_space>(0, population_size_),
      KOKKOS_LAMBDA(const int i) {
        Individual& individual = population(i);
        individual.genome = Kokkos::View<double*, memory_space>("genome", genome_size_);
        
        // Initialize with random values
        auto rand_gen = rand_pool_.get_state();
        for (int j = 0; j < genome_size_; ++j) {
          individual.genome(j) = rand_gen.drand(0.0, 1.0);
        }
        rand_pool_.free_state(rand_gen);
      });
    
    return population;
  }
  
  /// Evaluate fitness in parallel
  template<class FitnessFunc>
  void evaluate_fitness(population_view_type& population, 
                       FitnessFunc fitness_func) const {
    Kokkos::parallel_for("EvolutionaryOptimizer::evaluate_fitness",
      Kokkos::RangePolicy<execution_space>(0, population_size_),
      KOKKOS_LAMBDA(const int i) {
        Individual& individual = population(i);
        individual.fitness = fitness_func(individual.genome);
      });
  }
  
  /// Selection and mutation step
  void evolve_generation(population_view_type& population, 
                        double mutation_rate = 0.1) const {
    Kokkos::parallel_for("EvolutionaryOptimizer::evolve",
      Kokkos::RangePolicy<execution_space>(0, population_size_),
      KOKKOS_LAMBDA(const int i) {
        Individual& individual = population(i);
        
        // Simple mutation
        auto rand_gen = rand_pool_.get_state();
        for (int j = 0; j < genome_size_; ++j) {
          if (rand_gen.drand(0.0, 1.0) < mutation_rate) {
            individual.genome(j) += rand_gen.drand(-0.1, 0.1);
            // Clamp to [0, 1]
            individual.genome(j) = Kokkos::min(1.0, Kokkos::max(0.0, individual.genome(j)));
          }
        }
        rand_pool_.free_state(rand_gen);
      });
  }
};

/// \class InferenceEngine
/// \brief Parallel inference engine for probabilistic reasoning
///
/// Implements parallel probabilistic inference algorithms for cognitive reasoning
/// using Kokkos execution policies.
template<class ExecutionSpace = Kokkos::DefaultExecutionSpace>
class InferenceEngine {
public:
  using execution_space = ExecutionSpace;
  using memory_space = typename ExecutionSpace::memory_space;
  using atom_type = typename AtomSpace<ExecutionSpace>::Atom;
  
  /// Truth value for probabilistic reasoning
  struct TruthValue {
    double strength;
    double confidence;
    double count;  // Evidence count
    
    KOKKOS_INLINE_FUNCTION
    TruthValue() : strength(0.5), confidence(0.0), count(0.0) {}
    
    KOKKOS_INLINE_FUNCTION
    TruthValue(double s, double c, double cnt = 1.0) 
      : strength(s), confidence(c), count(cnt) {}
  };

  using truth_view_type = Kokkos::View<TruthValue*, memory_space>;

private:
  
public:
  /// Parallel deduction rule application
  template<class AtomSpaceType>
  void apply_deduction_rule(const AtomSpaceType& atomspace, 
                           truth_view_type& truth_values) const {
    const auto& atoms = atomspace.get_atoms_view();
    const int num_atoms = atomspace.size();
    
    Kokkos::parallel_for("InferenceEngine::deduction",
      Kokkos::RangePolicy<execution_space>(0, num_atoms),
      KOKKOS_LAMBDA(const int i) {
        const atom_type& atom = atoms(i);
        
        if (atom.type == AtomSpace<ExecutionSpace>::INHERITANCE_LINK) {
          // Apply deduction rule: If A->B and B->C then A->C
          TruthValue tv1(atom.strength, atom.confidence);
          TruthValue result = deduction_formula(tv1, tv1); // Simplified
          truth_values(i) = result;
        }
      });
  }
  
  /// Parallel revision (belief merging)
  void revision_parallel(truth_view_type& truth_values1,
                        const truth_view_type& truth_values2) const {
    const int num_values = truth_values1.extent(0);
    
    Kokkos::parallel_for("InferenceEngine::revision",
      Kokkos::RangePolicy<execution_space>(0, num_values),
      KOKKOS_LAMBDA(const int i) {
        const TruthValue& tv1 = truth_values1(i);
        const TruthValue& tv2 = truth_values2(i);
        
        TruthValue result = revision_formula(tv1, tv2);
        truth_values1(i) = result;
      });
  }

private:
  /// Deduction inference formula
  KOKKOS_INLINE_FUNCTION
  TruthValue deduction_formula(const TruthValue& tv1, const TruthValue& tv2) const {
    double strength = tv1.strength * tv2.strength;
    double confidence = tv1.confidence * tv2.confidence * strength;
    double count = Kokkos::min(tv1.count, tv2.count);
    
    return TruthValue(strength, confidence, count);
  }
  
  /// Revision (belief merging) formula
  KOKKOS_INLINE_FUNCTION
  TruthValue revision_formula(const TruthValue& tv1, const TruthValue& tv2) const {
    double w1 = tv1.confidence * (1.0 - tv2.confidence);
    double w2 = tv2.confidence * (1.0 - tv1.confidence);
    double w = w1 + w2;
    
    if (w > 0.0) {
      double strength = (w1 * tv1.strength + w2 * tv2.strength) / w;
      double confidence = w / (1.0 - Kokkos::min(tv1.confidence, tv2.confidence));
      double count = tv1.count + tv2.count;
      
      return TruthValue(strength, confidence, count);
    }
    
    return tv1; // Return first if no update possible
  }
};

/// \namespace Utilities
/// Utility functions for cognitive algorithms
namespace Utilities {

/// Parallel reduction for finding maximum fitness
template<class ExecutionSpace, class PopulationView>
typename PopulationView::non_const_value_type
find_best_individual(const PopulationView& population) {
  using individual_type = typename PopulationView::non_const_value_type;
  
  individual_type best_individual;
  double best_fitness = -1e10;
  
  Kokkos::parallel_reduce("find_best_individual",
    Kokkos::RangePolicy<ExecutionSpace>(0, population.extent(0)),
    KOKKOS_LAMBDA(const int i, double& local_best) {
      if (population(i).fitness > local_best) {
        local_best = population(i).fitness;
      }
    }, Kokkos::Max<double>(best_fitness));
  
  // Find the individual with best fitness
  Kokkos::parallel_for("get_best_individual",
    Kokkos::RangePolicy<ExecutionSpace>(0, population.extent(0)),
    KOKKOS_LAMBDA(const int i) {
      if (population(i).fitness == best_fitness) {
        best_individual = population(i);
      }
    });
  
  return best_individual;
}

} // namespace Utilities
} // namespace Algorithms
} // namespace OpenCog
} // namespace Kokkos

#endif // KOKKOS_OPENCOG_ALGORITHMS_HPP