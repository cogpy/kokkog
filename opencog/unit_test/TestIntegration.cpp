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

class TestOpenCogIntegration : public ::testing::Test {
protected:
  void SetUp() override {
    // Setup cognitive system
    cognitive_system_ = std::make_unique<Kokkos::OpenCog::DefaultCognitiveSystem>(100);
  }
  
  void TearDown() override {
    cognitive_system_.reset();
  }
  
  std::unique_ptr<Kokkos::OpenCog::DefaultCognitiveSystem> cognitive_system_;
};

TEST_F(TestOpenCogIntegration, CognitiveSystemConstruction) {
  EXPECT_NE(cognitive_system_.get(), nullptr);
  
  // Test that components are accessible
  auto& atomspace = cognitive_system_->atomspace();
  auto& pattern_matcher = cognitive_system_->pattern_matcher();
  auto& inference_engine = cognitive_system_->inference_engine();
  auto& optimizer = cognitive_system_->optimizer();
  auto& workspace = cognitive_system_->workspace();
  
  EXPECT_EQ(atomspace.size(), 0);
}

TEST_F(TestOpenCogIntegration, BasicCognitiveWorkflow) {
  auto& atomspace = cognitive_system_->atomspace();
  auto& pattern_matcher = cognitive_system_->pattern_matcher();
  
  // 1. Add some atoms to the atomspace
  int concept1 = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
  int concept2 = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.85, 0.75);
  int link1 = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::INHERITANCE_LINK, 0.8, 0.9);
  
  EXPECT_EQ(atomspace.size(), 3);
  
  // 2. Perform pattern matching
  auto results = pattern_matcher.find_matching_atoms(atomspace,
    KOKKOS_LAMBDA(const Kokkos::OpenCog::AtomSpace<>::Atom& atom) {
      return atom.type == Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE;
    });
  
  auto results_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), results);
  
  int concept_count = 0;
  for (int i = 0; i < results_host.extent(0); ++i) {
    if (results_host(i).valid) {
      concept_count++;
    }
  }
  
  EXPECT_EQ(concept_count, 2);  // Should find 2 concept nodes
}

TEST_F(TestOpenCogIntegration, CognitiveCycleExecution) {
  auto& atomspace = cognitive_system_->atomspace();
  
  // Add test atoms
  atomspace.add_atom(Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
  atomspace.add_atom(Kokkos::OpenCog::AtomSpace<>::INHERITANCE_LINK, 0.85, 0.9);
  atomspace.add_atom(Kokkos::OpenCog::AtomSpace<>::SIMILARITY_LINK, 0.7, 0.75);
  
  // Run cognitive cycle
  EXPECT_NO_THROW(cognitive_system_->cognitive_cycle());
  
  // Verify atomspace still has the atoms
  EXPECT_EQ(atomspace.size(), 3);
}

TEST_F(TestOpenCogIntegration, LearningFromExperience) {
  // Create experience data
  Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space> 
    experience("experience", 20);
    
  // Fill with test data
  Kokkos::parallel_for("fill_experience",
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, 20),
    KOKKOS_LAMBDA(const int i) {
      experience(i) = 0.05 * i;
    });
  
  // Test learning process
  EXPECT_NO_THROW(cognitive_system_->learn_from_experience(experience));
}

TEST_F(TestOpenCogIntegration, SystemStatistics) {
  auto& atomspace = cognitive_system_->atomspace();
  
  // Add various types of atoms
  atomspace.add_atom(Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
  atomspace.add_atom(Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.85, 0.75);
  atomspace.add_atom(Kokkos::OpenCog::AtomSpace<>::PREDICATE_NODE, 0.7, 0.8);
  atomspace.add_atom(Kokkos::OpenCog::AtomSpace<>::INHERITANCE_LINK, 0.8, 0.9);
  atomspace.add_atom(Kokkos::OpenCog::AtomSpace<>::SIMILARITY_LINK, 0.75, 0.85);
  
  auto stats = cognitive_system_->get_statistics();
  
  EXPECT_EQ(stats.num_atoms, 5);
  EXPECT_EQ(stats.num_concepts, 2);  // 2 concept nodes
  EXPECT_EQ(stats.num_links, 2);     // 2 links
  EXPECT_GT(stats.average_confidence, 0.0);
  EXPECT_GT(stats.total_memory_used, 0.0);
}

TEST_F(TestOpenCogIntegration, FullCognitivePipeline) {
  auto& atomspace = cognitive_system_->atomspace();
  auto& pattern_matcher = cognitive_system_->pattern_matcher();
  auto& inference_engine = cognitive_system_->inference_engine();
  
  // 1. Build knowledge base
  int concept_a = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
  int concept_b = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.85, 0.75);
  int concept_c = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.8, 0.9);
    
  int inh_ab = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::INHERITANCE_LINK, 0.8, 0.85);
  int inh_bc = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::INHERITANCE_LINK, 0.75, 0.8);
  
  // 2. Pattern matching for high-confidence atoms
  auto high_conf_results = pattern_matcher.find_matching_atoms(atomspace,
    KOKKOS_LAMBDA(const Kokkos::OpenCog::AtomSpace<>::Atom& atom) {
      return atom.confidence > 0.8;
    }, 0.8);
    
  auto high_conf_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), high_conf_results);
  
  int high_conf_count = 0;
  for (int i = 0; i < high_conf_host.extent(0); ++i) {
    if (high_conf_host(i).valid) {
      high_conf_count++;
    }
  }
  
  EXPECT_GT(high_conf_count, 0);
  
  // 3. Inference on inheritance links
  using TruthView = typename Kokkos::OpenCog::Algorithms::InferenceEngine<>::truth_view_type;
  TruthView truth_values("truth_values", atomspace.size());
  
  inference_engine.apply_deduction_rule(atomspace, truth_values);
  
  // Verify inference completed
  auto truth_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), truth_values);
  EXPECT_EQ(truth_host.extent(0), atomspace.size());
  
  // 4. Run full cognitive cycle
  cognitive_system_->cognitive_cycle();
  
  // 5. Get final statistics
  auto final_stats = cognitive_system_->get_statistics();
  EXPECT_EQ(final_stats.num_atoms, 5);
  EXPECT_GT(final_stats.average_confidence, 0.0);
}

TEST_F(TestOpenCogIntegration, VersionInformation) {
  EXPECT_EQ(Kokkos::OpenCog::Version::major, 1);
  EXPECT_EQ(Kokkos::OpenCog::Version::minor, 0);
  EXPECT_EQ(Kokkos::OpenCog::Version::patch, 0);
  EXPECT_STREQ(Kokkos::OpenCog::Version::string, "1.0.0");
  EXPECT_NE(Kokkos::OpenCog::Version::description, nullptr);
}

#ifdef KOKKOS_ENABLE_SERIAL
TEST_F(TestOpenCogIntegration, SerialCognitiveSystem) {
  Kokkos::OpenCog::SerialCognitiveSystem serial_system(50);
  
  auto& atomspace = serial_system.atomspace();
  atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<Kokkos::Serial>::CONCEPT_NODE, 0.8, 0.9);
  
  EXPECT_EQ(atomspace.size(), 1);
  
  // Run cognitive cycle
  EXPECT_NO_THROW(serial_system.cognitive_cycle());
}
#endif

#ifdef KOKKOS_ENABLE_OPENMP
TEST_F(TestOpenCogIntegration, OpenMPCognitiveSystem) {
  Kokkos::OpenCog::OpenMPCognitiveSystem omp_system(50);
  
  auto& atomspace = omp_system.atomspace();
  atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<Kokkos::OpenMP>::PREDICATE_NODE, 0.75, 0.85);
  
  EXPECT_EQ(atomspace.size(), 1);
  
  // Run cognitive cycle
  EXPECT_NO_THROW(omp_system.cognitive_cycle());
}
#endif

} // namespace Test

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  
  ::testing::InitGoogleTest(&argc, argv);
  int result = RUN_ALL_TESTS();
  
  Kokkos::finalize();
  return result;
}