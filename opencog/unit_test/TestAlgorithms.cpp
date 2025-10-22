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

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include "../src/Kokkos_OpenCog.hpp"

namespace Test {

class TestOpenCogAlgorithms : public ::testing::Test {
protected:
  void SetUp() override {
    // Setup test atomspace with some atoms
    atomspace_ = std::make_unique<Kokkos::OpenCog::AtomSpace<>>(100);
    
    // Add test atoms
    concept1_ = atomspace_->add_atom(
      Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
    concept2_ = atomspace_->add_atom(
      Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.7, 0.85);
    link1_ = atomspace_->add_atom(
      Kokkos::OpenCog::AtomSpace<>::INHERITANCE_LINK, 0.8, 0.9);
    predicate1_ = atomspace_->add_atom(
      Kokkos::OpenCog::AtomSpace<>::PREDICATE_NODE, 0.6, 0.7);
  }
  
  void TearDown() override {
    atomspace_.reset();
  }
  
  std::unique_ptr<Kokkos::OpenCog::AtomSpace<>> atomspace_;
  int concept1_, concept2_, link1_, predicate1_;
};

TEST_F(TestOpenCogAlgorithms, PatternMatcherConstruction) {
  Kokkos::OpenCog::Algorithms::PatternMatcher<> matcher;
  // Test passes if constructor completes without error
  SUCCEED();
}

TEST_F(TestOpenCogAlgorithms, PatternMatchingConceptNodes) {
  Kokkos::OpenCog::Algorithms::PatternMatcher<> matcher;
  
  // Find all concept nodes
  auto results = matcher.find_matching_atoms(*atomspace_,
    KOKKOS_LAMBDA(const Kokkos::OpenCog::AtomSpace<>::Atom& atom) {
      return atom.type == Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE;
    });
  
  // Copy results to host for verification
  auto results_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), results);
  
  // Count valid results
  int valid_count = 0;
  for (int i = 0; i < results_host.extent(0); ++i) {
    if (results_host(i).valid) {
      valid_count++;
    }
  }
  
  EXPECT_EQ(valid_count, 2); // Should find 2 concept nodes
}

TEST_F(TestOpenCogAlgorithms, PatternMatchingHighConfidence) {
  Kokkos::OpenCog::Algorithms::PatternMatcher<> matcher;
  
  // Find atoms with confidence > 0.8
  auto results = matcher.find_matching_atoms(*atomspace_,
    KOKKOS_LAMBDA(const Kokkos::OpenCog::AtomSpace<>::Atom& atom) {
      return atom.confidence > 0.8;
    });
  
  auto results_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), results);
  
  int high_confidence_count = 0;
  for (int i = 0; i < results_host.extent(0); ++i) {
    if (results_host(i).valid) {
      high_confidence_count++;
      // Verify confidence is indeed > 0.8
      EXPECT_GT(results_host(i).confidence, 0.8);
    }
  }
  
  EXPECT_GT(high_confidence_count, 0);
}

TEST_F(TestOpenCogAlgorithms, SimilarityMatching) {
  Kokkos::OpenCog::Algorithms::PatternMatcher<> matcher;
  
  // Create a target atom for similarity
  Kokkos::OpenCog::AtomSpace<>::Atom target_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 999, 0.85, 0.8);
  
  // Find similar atoms
  auto results = matcher.find_similar_atoms(*atomspace_, target_atom, 0.5);
  
  auto results_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), results);
  
  // Should find at least some similar atoms
  int similar_count = 0;
  for (int i = 0; i < results_host.extent(0); ++i) {
    if (results_host(i).valid) {
      similar_count++;
    }
  }
  
  EXPECT_GT(similar_count, 0);
}

TEST_F(TestOpenCogAlgorithms, InferenceEngineConstruction) {
  Kokkos::OpenCog::Algorithms::InferenceEngine<> inference;
  // Test passes if constructor completes without error
  SUCCEED();
}

TEST_F(TestOpenCogAlgorithms, DeductionRule) {
  Kokkos::OpenCog::Algorithms::InferenceEngine<> inference;
  
  using TruthView = typename Kokkos::OpenCog::Algorithms::InferenceEngine<>::truth_view_type;
  TruthView truth_values("truth_values", atomspace_->size());
  
  // Apply deduction rule
  inference.apply_deduction_rule(*atomspace_, truth_values);
  
  // Verify operation completed without error
  auto truth_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), truth_values);
    
  // Check that we have truth values for our atoms
  EXPECT_EQ(truth_host.extent(0), atomspace_->size());
}

TEST_F(TestOpenCogAlgorithms, RevisionInference) {
  Kokkos::OpenCog::Algorithms::InferenceEngine<> inference;
  
  using TruthView = typename Kokkos::OpenCog::Algorithms::InferenceEngine<>::truth_view_type;
  TruthView truth_values1("truth_values1", 3);
  TruthView truth_values2("truth_values2", 3);
  
  // Initialize with some test values
  Kokkos::parallel_for("init_truth_values",
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, 3),
    KOKKOS_LAMBDA(const int i) {
      using TruthValue = typename Kokkos::OpenCog::Algorithms::InferenceEngine<>::TruthValue;
      truth_values1(i) = TruthValue(0.8, 0.7, 1.0);
      truth_values2(i) = TruthValue(0.6, 0.8, 1.0);
    });
  
  // Apply revision
  inference.revision_parallel(truth_values1, truth_values2);
  
  // Verify operation completed
  auto result_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), truth_values1);
  
  EXPECT_EQ(result_host.extent(0), 3);
}

TEST_F(TestOpenCogAlgorithms, EvolutionaryOptimizer) {
  const int pop_size = 10;
  const int genome_size = 5;
  
  Kokkos::OpenCog::Algorithms::EvolutionaryOptimizer<> optimizer(
    pop_size, genome_size);
  
  // Initialize population
  auto population = optimizer.initialize_population();
  
  // Verify population size
  EXPECT_EQ(population.extent(0), pop_size);
  
  // Define simple fitness function
  auto fitness_func = KOKKOS_LAMBDA(const Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space>& genome) {
    double fitness = 0.0;
    for (int i = 0; i < genome.extent(0); ++i) {
      fitness += genome(i);
    }
    return fitness;
  };
  
  // Evaluate fitness
  optimizer.evaluate_fitness(population, fitness_func);
  
  // Evolve one generation
  optimizer.evolve_generation(population, 0.1);
  
  // Test completed successfully
  SUCCEED();
}

} // namespace Test

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  
  ::testing::InitGoogleTest(&argc, argv);
  int result = RUN_ALL_TESTS();
  
  Kokkos::finalize();
  return result;
}