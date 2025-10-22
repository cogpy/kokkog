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

#ifndef KOKKOS_OPENCOG_HPP
#define KOKKOS_OPENCOG_HPP

/// \file Kokkos_OpenCog.hpp
/// \brief Main header for OpenCog integration with Kokkos
///
/// This file provides the complete integration of OpenCog's cognitive computing
/// framework with Kokkos parallel execution and memory abstraction ecosystem.
/// 
/// OpenCog is an open-source software project aimed at advancing artificial 
/// general intelligence (AGI) through a unified cognitive architecture. This 
/// integration provides:
///
/// - Performance-portable AtomSpace implementation using Kokkos memory spaces
/// - Parallel cognitive evaluators and inference engines  
/// - Evolutionary optimization algorithms (MOSES-like) with Kokkos parallelization
/// - Memory management optimized for cognitive computing workloads
/// - High-performance pattern matching and similarity computation
///
/// Usage Example:
/// \code
/// #include <Kokkos_OpenCog.hpp>
///
/// // Create an AtomSpace with default execution space
/// Kokkos::OpenCog::AtomSpace<> atomspace(10000);
/// 
/// // Add atoms to the space
/// int concept_handle = atomspace.add_atom(
///   Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
///   
/// // Create parallel evaluator
/// Kokkos::OpenCog::PLNInference<> pln_engine;
/// pln_engine.infer_inheritance(atomspace);
///
/// // Pattern matching
/// Kokkos::OpenCog::Algorithms::PatternMatcher<> matcher;
/// auto results = matcher.find_matching_atoms(atomspace, 
///   KOKKOS_LAMBDA(const auto& atom) { 
///     return atom.type == Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE; 
///   });
/// \endcode

// Core OpenCog functionality
#include "Kokkos_OpenCog_Core.hpp"

// Memory management abstractions  
#include "Kokkos_OpenCog_Memory.hpp"

// Parallel algorithms for cognitive computing
#include "Kokkos_OpenCog_Algorithms.hpp"

namespace Kokkos {
namespace OpenCog {

/// \brief Version information for OpenCog-Kokkos integration
struct Version {
  static constexpr int major = 1;
  static constexpr int minor = 0; 
  static constexpr int patch = 0;
  static constexpr const char* string = "1.0.0";
  static constexpr const char* description = 
    "OpenCog integration with Kokkos parallel execution and memory abstraction";
};

/// \class CognitiveSystem
/// \brief Complete cognitive computing system with Kokkos backend
///
/// This class provides a high-level interface to the entire OpenCog-Kokkos
/// ecosystem, combining AtomSpace, inference engines, pattern matching,
/// and evolutionary optimization in a unified system.
template<class ExecutionSpace = Kokkos::DefaultExecutionSpace>
class CognitiveSystem {
public:
  using execution_space = ExecutionSpace;
  using memory_space = typename ExecutionSpace::memory_space;
  using atomspace_type = AtomSpace<ExecutionSpace>;
  using pattern_matcher_type = Algorithms::PatternMatcher<ExecutionSpace>;
  using inference_engine_type = Algorithms::InferenceEngine<ExecutionSpace>;
  using evolutionary_optimizer_type = Algorithms::EvolutionaryOptimizer<ExecutionSpace>;
  using cognitive_workspace_type = CognitiveWorkspace<ExecutionSpace>;

private:
  atomspace_type atomspace_;
  pattern_matcher_type pattern_matcher_;
  inference_engine_type inference_engine_;
  evolutionary_optimizer_type optimizer_;
  cognitive_workspace_type workspace_;
  
public:
  /// Constructor
  CognitiveSystem(int initial_atomspace_capacity = 10000,
                 int optimizer_population_size = 100,
                 int optimizer_genome_size = 50)
    : atomspace_(initial_atomspace_capacity),
      optimizer_(optimizer_population_size, optimizer_genome_size) {
  }
  
  /// Get AtomSpace reference
  atomspace_type& atomspace() { return atomspace_; }
  const atomspace_type& atomspace() const { return atomspace_; }
  
  /// Get pattern matcher
  pattern_matcher_type& pattern_matcher() { return pattern_matcher_; }
  const pattern_matcher_type& pattern_matcher() const { return pattern_matcher_; }
  
  /// Get inference engine
  inference_engine_type& inference_engine() { return inference_engine_; }
  const inference_engine_type& inference_engine() const { return inference_engine_; }
  
  /// Get evolutionary optimizer
  evolutionary_optimizer_type& optimizer() { return optimizer_; }
  const evolutionary_optimizer_type& optimizer() const { return optimizer_; }
  
  /// Get workspace
  cognitive_workspace_type& workspace() { return workspace_; }
  const cognitive_workspace_type& workspace() const { return workspace_; }
  
  /// High-level cognitive processing step
  void cognitive_cycle() {
    // 1. Run pattern matching to find interesting patterns
    auto pattern_results = pattern_matcher_.find_matching_atoms(atomspace_,
      KOKKOS_LAMBDA(const typename atomspace_type::Atom& atom) {
        return atom.confidence > 0.5; // Find high-confidence atoms
      });
    
    // 2. Apply inference rules
    using truth_view_type = typename inference_engine_type::truth_view_type;
    truth_view_type truth_values("truth_values", atomspace_.size());
    inference_engine_.apply_deduction_rule(atomspace_, truth_values);
    
    // 3. Update AtomSpace with new inferences (simplified)
    // In a complete implementation, this would update the actual AtomSpace
    
    Kokkos::fence(); // Ensure all parallel operations complete
  }
  
  /// Learn from experience using evolutionary optimization
  template<class ExperienceData>
  void learn_from_experience(const ExperienceData& experience) {
    // Initialize population for learning
    auto population = optimizer_.initialize_population();
    
    // Define fitness function based on experience
    auto fitness_func = KOKKOS_LAMBDA(const Kokkos::View<double*, memory_space>& genome) {
      // Simplified fitness based on how well the genome explains the experience
      double fitness = 0.0;
      for (int i = 0; i < genome.extent(0); ++i) {
        fitness += genome(i) * 0.1; // Placeholder calculation
      }
      return fitness;
    };
    
    // Evolutionary learning loop
    for (int generation = 0; generation < 10; ++generation) {
      optimizer_.evaluate_fitness(population, fitness_func);
      optimizer_.evolve_generation(population);
    }
    
    // Apply best solution to cognitive system (simplified)
    // In practice, this would update cognitive parameters
  }
  
  /// System statistics
  struct Statistics {
    int num_atoms;
    int num_concepts;
    int num_links;
    double average_confidence;
    double total_memory_used;
  };
  
  /// Get system statistics
  Statistics get_statistics() const {
    Statistics stats;
    stats.num_atoms = atomspace_.size();
    
    // Compute statistics in parallel
    int concept_count = 0;
    int link_count = 0;
    double confidence_sum = 0.0;
    
    const auto& atoms = atomspace_.get_atoms_view();
    
    Kokkos::parallel_reduce("CognitiveSystem::compute_stats",
      Kokkos::RangePolicy<execution_space>(0, atomspace_.size()),
      KOKKOS_LAMBDA(const int i, int& concepts, int& links, double& conf_sum) {
        const auto& atom = atoms(i);
        
        if (atom.type == atomspace_type::CONCEPT_NODE) {
          concepts++;
        } else if (atom.type == atomspace_type::INHERITANCE_LINK ||
                  atom.type == atomspace_type::SIMILARITY_LINK) {
          links++;
        }
        
        conf_sum += atom.confidence;
      }, 
      concept_count, link_count, confidence_sum);
    
    stats.num_concepts = concept_count;
    stats.num_links = link_count;
    stats.average_confidence = (stats.num_atoms > 0) ? 
      confidence_sum / stats.num_atoms : 0.0;
    
    // Memory usage would need platform-specific implementation
    stats.total_memory_used = stats.num_atoms * sizeof(typename atomspace_type::Atom);
    
    return stats;
  }
};

/// \brief Convenience aliases for common usage patterns
using DefaultCognitiveSystem = CognitiveSystem<Kokkos::DefaultExecutionSpace>;

#ifdef KOKKOS_ENABLE_SERIAL
using SerialCognitiveSystem = CognitiveSystem<Kokkos::Serial>;
#endif

#ifdef KOKKOS_ENABLE_OPENMP
using OpenMPCognitiveSystem = CognitiveSystem<Kokkos::OpenMP>;
#endif

#ifdef KOKKOS_ENABLE_CUDA
using CudaCognitiveSystem = CognitiveSystem<Kokkos::Cuda>;
#endif

#ifdef KOKKOS_ENABLE_HIP
using HipCognitiveSystem = CognitiveSystem<Kokkos::HIP>;
#endif

#ifdef KOKKOS_ENABLE_SYCL
using SyclCognitiveSystem = CognitiveSystem<Kokkos::Experimental::SYCL>;
#endif

} // namespace OpenCog
} // namespace Kokkos

#endif // KOKKOS_OPENCOG_HPP