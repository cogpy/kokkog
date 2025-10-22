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

class TestOpenCogMemory : public ::testing::Test {
protected:
  void SetUp() override {
    // Test setup
  }
  
  void TearDown() override {
    // Test cleanup
  }
};

TEST_F(TestOpenCogMemory, CognitiveMemorySpaceConstruction) {
  Kokkos::OpenCog::CognitiveMemorySpace<> memory_space;
  // Test passes if constructor completes without error
  SUCCEED();
}

TEST_F(TestOpenCogMemory, MemoryViewAllocation) {
  Kokkos::OpenCog::CognitiveMemorySpace<> memory_space;
  
  // Test allocating views for different memory categories
  auto hot_view = memory_space.allocate_view<double>(100, "hot_atoms",
    Kokkos::OpenCog::CognitiveMemorySpace<>::HOT_ATOMS);
  auto cold_view = memory_space.allocate_view<int>(50, "cold_atoms",
    Kokkos::OpenCog::CognitiveMemorySpace<>::COLD_ATOMS);
  auto working_view = memory_space.allocate_view<float>(200, "working_memory",
    Kokkos::OpenCog::CognitiveMemorySpace<>::WORKING_MEMORY);
  
  EXPECT_EQ(hot_view.extent(0), 100);
  EXPECT_EQ(cold_view.extent(0), 50);
  EXPECT_EQ(working_view.extent(0), 200);
}

TEST_F(TestOpenCogMemory, AtomTableConstruction) {
  const int capacity = 100;
  Kokkos::OpenCog::AtomTable<> atom_table(capacity);
  
  EXPECT_EQ(atom_table.size(), 0);
}

TEST_F(TestOpenCogMemory, AtomTableInsertion) {
  Kokkos::OpenCog::AtomTable<> atom_table(100);
  
  using atom_type = typename Kokkos::OpenCog::AtomSpace<>::Atom;
  atom_type test_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 42, 0.8, 0.9);
  
  int result = atom_table.insert_atom(test_atom);
  
  EXPECT_NE(result, -1);
  EXPECT_EQ(atom_table.size(), 1);
}

TEST_F(TestOpenCogMemory, AtomTableRetrieval) {
  Kokkos::OpenCog::AtomTable<> atom_table(100);
  
  using atom_type = typename Kokkos::OpenCog::AtomSpace<>::Atom;
  atom_type test_atom(
    Kokkos::OpenCog::AtomSpace<>::PREDICATE_NODE, 123, 0.7, 0.85);
  
  int index = atom_table.insert_atom(test_atom);
  EXPECT_NE(index, -1);
  
  // Test retrieval by index
  const atom_type& retrieved = atom_table[index];
  EXPECT_EQ(retrieved.type, Kokkos::OpenCog::AtomSpace<>::PREDICATE_NODE);
  EXPECT_EQ(retrieved.handle, 123);
  EXPECT_DOUBLE_EQ(retrieved.strength, 0.7);
  EXPECT_DOUBLE_EQ(retrieved.confidence, 0.85);
}

TEST_F(TestOpenCogMemory, AtomTableParallelFind) {
  Kokkos::OpenCog::AtomTable<> atom_table(100);
  
  using atom_type = typename Kokkos::OpenCog::AtomSpace<>::Atom;
  atom_type test_atom(
    Kokkos::OpenCog::AtomSpace<>::SIMILARITY_LINK, 999, 0.6, 0.75);
  
  int index = atom_table.insert_atom(test_atom);
  EXPECT_NE(index, -1);
  
  // Test parallel find
  using result_view = Kokkos::View<int*, Kokkos::DefaultExecutionSpace::memory_space>;
  result_view result("find_result", 1);
  
  atom_table.find_atom_parallel(999, result);
  
  auto result_host = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), result);
  
  EXPECT_EQ(result_host(0), index);
}

TEST_F(TestOpenCogMemory, CognitiveWorkspaceConstruction) {
  const size_t workspace_size = 2048;
  Kokkos::OpenCog::CognitiveWorkspace<> workspace(workspace_size);
  
  // Test passes if constructor completes without error
  SUCCEED();
}

TEST_F(TestOpenCogMemory, WorkspaceMemoryAllocation) {
  Kokkos::OpenCog::CognitiveWorkspace<> workspace;
  
  // Allocate persistent workspace memory
  const int count = 100;
  auto work_view = workspace.allocate_workspace<double>(count);
  
  EXPECT_EQ(work_view.extent(0), count);
  
  // Test that we can use the allocated memory
  Kokkos::parallel_for("test_workspace", 
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, count),
    KOKKOS_LAMBDA(const int i) {
      work_view(i) = static_cast<double>(i) * 0.5;
    });
  
  // Copy to host and verify
  auto host_view = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), work_view);
  
  for (int i = 0; i < 10; ++i) {  // Check first few values
    EXPECT_DOUBLE_EQ(host_view(i), i * 0.5);
  }
}

TEST_F(TestOpenCogMemory, WorkspaceMemoryManager) {
  Kokkos::OpenCog::CognitiveWorkspace<> workspace;
  
  auto& memory_manager = workspace.memory_manager();
  
  // Test allocating views through memory manager
  auto test_view = memory_manager.allocate_view<double>(75, "test_atoms",
    Kokkos::OpenCog::CognitiveMemorySpace<>::HOT_ATOMS);
  
  EXPECT_EQ(test_view.extent(0), 75);
}

#ifdef KOKKOS_ENABLE_SERIAL
TEST_F(TestOpenCogMemory, SerialMemoryOperations) {
  Kokkos::OpenCog::AtomTable<Kokkos::Serial> serial_table(50);
  
  using atom_type = typename Kokkos::OpenCog::AtomSpace<Kokkos::Serial>::Atom;
  atom_type test_atom(
    Kokkos::OpenCog::AtomSpace<Kokkos::Serial>::CONCEPT_NODE, 101, 0.9, 0.8);
  
  int index = serial_table.insert_atom(test_atom);
  EXPECT_NE(index, -1);
  EXPECT_EQ(serial_table.size(), 1);
}
#endif

#ifdef KOKKOS_ENABLE_OPENMP
TEST_F(TestOpenCogMemory, OpenMPMemoryOperations) {
  Kokkos::OpenCog::CognitiveWorkspace<Kokkos::OpenMP> omp_workspace;
  
  auto work_view = omp_workspace.allocate_workspace<int>(50);
  EXPECT_EQ(work_view.extent(0), 50);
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