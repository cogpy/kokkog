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

/// \file example_opencog_integration.cpp
/// \brief Example demonstrating OpenCog integration with Kokkos
///
/// This example shows how to use the OpenCog-Kokkos integration for
/// cognitive computing with performance-portable parallel execution.

#include <iostream>
#include <Kokkos_Core.hpp>
#include "src/Kokkos_OpenCog.hpp"

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  
  {
    std::cout << "OpenCog-Kokkos Integration Example\n";
    std::cout << "==================================\n";
    
    // Display version information
    std::cout << "OpenCog-Kokkos Version: " << Kokkos::OpenCog::Version::string << "\n";
    std::cout << "Description: " << Kokkos::OpenCog::Version::description << "\n\n";
    
    // Create a cognitive system with default execution space
    Kokkos::OpenCog::DefaultCognitiveSystem cognitive_system(1000);
    
    std::cout << "1. Creating AtomSpace and adding atoms...\n";
    
    // Get reference to the AtomSpace
    auto& atomspace = cognitive_system.atomspace();
    
    // Add some concept nodes
    int concept1 = atomspace.add_atom(
      Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
    int concept2 = atomspace.add_atom(
      Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.85, 0.75);
    int concept3 = atomspace.add_atom(
      Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.7, 0.9);
      
    // Add some inheritance links
    int link1 = atomspace.add_atom(
      Kokkos::OpenCog::AtomSpace<>::INHERITANCE_LINK, 0.8, 0.85);
    int link2 = atomspace.add_atom(
      Kokkos::OpenCog::AtomSpace<>::SIMILARITY_LINK, 0.75, 0.7);
      
    std::cout << "   Added " << atomspace.size() << " atoms to AtomSpace\n";
    
    std::cout << "\n2. Performing pattern matching...\n";
    
    // Pattern matching example
    auto& pattern_matcher = cognitive_system.pattern_matcher();
    
    // Find all concept nodes with high confidence
    auto concept_results = pattern_matcher.find_matching_atoms(atomspace,
      KOKKOS_LAMBDA(const Kokkos::OpenCog::AtomSpace<>::Atom& atom) {
        return atom.type == Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE && 
               atom.confidence > 0.7;
      }, 0.7);
    
    // Copy results to host for inspection
    auto concept_results_host = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), concept_results);
      
    int found_concepts = 0;
    for (int i = 0; i < concept_results_host.extent(0); ++i) {
      if (concept_results_host(i).valid) {
        found_concepts++;
      }
    }
    
    std::cout << "   Found " << found_concepts << " high-confidence concept nodes\n";
    
    std::cout << "\n3. Running cognitive cycle...\n";
    
    // Run a cognitive cycle
    cognitive_system.cognitive_cycle();
    
    std::cout << "   Cognitive cycle completed\n";
    
    std::cout << "\n4. Computing system statistics...\n";
    
    // Get system statistics
    auto stats = cognitive_system.get_statistics();
    
    std::cout << "   Total atoms: " << stats.num_atoms << "\n";
    std::cout << "   Concept nodes: " << stats.num_concepts << "\n"; 
    std::cout << "   Links: " << stats.num_links << "\n";
    std::cout << "   Average confidence: " << stats.average_confidence << "\n";
    std::cout << "   Memory used (approx): " << stats.total_memory_used << " bytes\n";
    
    std::cout << "\n5. Demonstrating evolutionary learning...\n";
    
    // Simple experience data for learning
    Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space> 
      experience_data("experience", 10);
      
    // Fill with some example experience data
    Kokkos::parallel_for("fill_experience", 
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, 10),
      KOKKOS_LAMBDA(const int i) {
        experience_data(i) = 0.1 * i;
      });
    
    cognitive_system.learn_from_experience(experience_data);
    
    std::cout << "   Learning from experience completed\n";
    
    std::cout << "\n6. Demonstrating inference engine...\n";
    
    // Create truth values for inference testing
    using InferenceEngine = Kokkos::OpenCog::Algorithms::InferenceEngine<>;
    using TruthView = typename InferenceEngine::truth_view_type;
    
    InferenceEngine inference;
    TruthView truth_values("truth_values", atomspace.size());
    
    // Apply deduction rules
    inference.apply_deduction_rule(atomspace, truth_values);
    
    std::cout << "   Inference rules applied\n";
    
    std::cout << "\nOpenCog-Kokkos Integration Example Complete!\n";
    std::cout << "============================================\n";
    
    // Display execution space information
    std::cout << "\nExecution Space Information:\n";
    std::cout << "Default execution space: " << 
      typeid(Kokkos::DefaultExecutionSpace).name() << "\n";
    std::cout << "Memory space: " << 
      typeid(Kokkos::DefaultExecutionSpace::memory_space).name() << "\n";
      
    #ifdef KOKKOS_ENABLE_OPENMP
    std::cout << "OpenMP enabled: Available for parallel cognitive processing\n";
    #endif
    
    #ifdef KOKKOS_ENABLE_CUDA  
    std::cout << "CUDA enabled: Available for GPU-accelerated cognitive processing\n";
    #endif
    
    #ifdef KOKKOS_ENABLE_HIP
    std::cout << "HIP enabled: Available for AMD GPU cognitive processing\n";
    #endif
    
    #ifdef KOKKOS_ENABLE_SYCL
    std::cout << "SYCL enabled: Available for heterogeneous cognitive processing\n";
    #endif
  }
  
  Kokkos::finalize();
  
  return 0;
}