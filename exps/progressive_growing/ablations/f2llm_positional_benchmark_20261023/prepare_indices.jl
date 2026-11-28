using Random, PyCall
np=pyimport("numpy")
const EXP=ENV["TOKEN_REF_EXP"]
# Match the production load_raw_sentence_data RNG calls and order exactly.
rng=MersenneTwister(0)
trn_perm=randperm(rng,8_000_000)
val_perm=randperm(rng,2_000_000)
np.save(joinpath(EXP,"top_train_indices.npy"),trn_perm[1:20_000].-1)
np.save(joinpath(EXP,"top_dev_indices.npy"),val_perm[1:5_000].-1)
np.save(joinpath(EXP,"evaluation_candidates.npy"),val_perm[5_001:end].-1)
