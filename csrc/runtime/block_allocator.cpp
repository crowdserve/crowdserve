#include "block_allocator.hpp"

#include <algorithm>
#include <stdexcept>

namespace servellm {

BlockAllocator::BlockAllocator(BlockPool& pool) : pool_(pool) {}


std::vector<BlockId> BlockAllocator::allocate(std::size_t count) {

    // check capacity before allocating anything (all or none logic)
    if(count > pool_.free_blocks_.size()){
        throw std::runtime_error("Insufficient free blocks!!");
    }

    std::vector<BlockId> result;
    result.reserve(count);

    //pop IDs from the free list
    for(std::size_t i = 0; i < count; i++){
        BlockId id = pool_.free_blocks_.back();
        pool_.free_blocks_.pop_back();

        pool_.allocated_[id] = 1;
        result.push_back(id);

    }

    return result;

}


void BlockAllocator::free(const std::vector<BlockId>& block_ids){

    for(std::size_t i = 0; i < block_ids.size(); i++){
        BlockId id = block_ids[i];

        if(id >= pool_.capacity_){
            throw std::out_of_range("Invalid Block ID");
        }
        if(pool_.allocated_[id] == 0){
            throw std::invalid_argument("Block is already free!");
        }

        // Rejecting duplicate ids
        for(std::size_t j = 0; j < i; j++){

            if(block_ids[j] == id){
                throw std::invalid_argument("Duplicate Block ID");
            }

        }

    }

    // Only change after all checks have passed

    pool_.free_blocks_.reserve(
        pool_.free_blocks_.size() + block_ids.size()
    );
    for(BlockId id : block_ids){
        pool_.allocated_[id] = 0;
        pool_.free_blocks_.push_back(id);
    }


}

std::size_t BlockAllocator::free_count() const noexcept{
    return pool_.free_blocks_.size();
}




} // namespace servellm