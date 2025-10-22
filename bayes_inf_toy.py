import numpy as np, matplotlib.pyplot as plt
from scipy.stats import poisson, truncnorm, norm, mode, t, nct, crystalball
import scipy.optimize as opt
import time
from matplotlib.backends.backend_pdf import PdfPages



### Defining the likelihood and prior

def new_likelihood_func(data, mu, sig):
    '''
    Compute the likelihood value for the given data and params

    Args:
        data (list) : This is an iterable containing all the observed values of data
        mu (float) : This is the mean of the distribution
        sig (float) : This is the standard deviation of the distribution

    Returns:
        likelihood (float) : The likelihood for the given values
    
    '''
    
    like = 1
    
    for i in data:
        like*= norm.pdf(i, mu, sig)
    
    return like


def prior(mu, mu_guess, sig):
    '''
    Compute the prior probability for the given data and params

    Args:
        mu (float) : This is the mean of the distribution
        mu_guess (float) : This is your guess for the mean of the distribution
        sig (float) : This is the standard deviation of the distribution

    Returns:
        prior (float) : The prior for the given values
    
    '''
    
    return norm.pdf(mu, mu_guess, sig)


### Numerator = likelihood * prior, and proposed state is the same as likelihood


def numerator(data, params, sigs, prior_guesses):
    '''
    Compute the likelihood*prior for the given data and params

    Args:
        data (list) : This is an iterable containing all the observed values of data
        params (float) : This is the mean of the distribution
        prior_guesses (float) : This is your guess for the mean of the distribution
        sig (float) : This is the standard deviation of the distribution

    Returns:
        numerator (float) : The likelihood*prior for the given values
    
    '''
    
    like = new_likelihood_func(data, params, sigs[1])
    pr = prior(params, prior_guesses, sigs[0])
    
    return like*pr

def proposed_state(curr_state, params, sigs):
    '''
    Propose a new state based on current state and params

    Args:
        curr_state (float) : This is the current state of the chain
        params (float) : This is the mean of the distribution
        sig (float) : This is the standard deviation of the distribution

    Returns:
        Randomly selected state based on distribution
    
    '''
    return norm.rvs(curr_state, sigs[2])
    #return poisson.rvs(curr_state)
    #return crystalball.rvs(curr_state, 3)


### MCMC Updater and the algorithm

def mcmc_updater(curr_state, curr_like, likelihood_function_, proposal_distr, data, sigs, prior_guesses):
    #Let curr_like and likelihood_func contain the info about prior as well
    #Now, can the prior distr be the proposal_distr?
    
    '''
    Propose a new state based on current state and params

    Args:
        curr_state (float) : This is the current state of the chain
        curr_like (float) : This is the likelihood of the current state of the chain
        likelihood_function_ : This is the function containing info about like*prior
        proposal_distr : This is the function that gives a new proposal state
        data (list) : This is an iterable containing all the observed values of data
        sigs (list) : This is the standard deviation of all the distributions
        prior_guesses (float) : This is your guess for the mean of the distribution
    
    Returns:
        The new state in the chain
    
    '''

    
    global acceptance
    
    proposed_state = proposal_distr(curr_state, prior_guesses, sigs)
    proposed_like = likelihood_function_(data, proposed_state, sigs, prior_guesses)
    
    #print("current state:", curr_state , "prposed state:", proposed_state ," current likelihood:", curr_like," proposed likelihood:", proposed_like)
    crit_value  = np.random.uniform(0,1)
    if proposed_like/curr_like > crit_value:
        acceptance += 1
        return proposed_state, proposed_like
    else: 
        return curr_state, curr_like


def metropolis_hastings(
        likelihood, proposal_distribution, initial_state, 
        data, sigs, prior_guesses, num_samples, burnin=0.2):
    """ Compute the Markov Chain Monte Carlo

    Args:
        likelihood (function): a function handle to compute the likelihood
        proposal_distribution (function): a function handle to compute the 
          next proposal state
        initial_state (list): The initial conditions to start the chain
        num_samples (integer): The number of samples to compute, 
          or length of the chain
        data (list) : This is an iterable containing all the observed values of data
        sigs (list) : This is the standard deviation of all the distributions
        prior_guesses (float) : This is your guess for the mean of the distribution
        burnin (float): a float value from 0 to 1.
          The percentage of chain considered to be the burnin length

    Returns:
        samples (list): The Markov Chain,
          samples from the posterior distribution
    """
    
    #samples = np.zeros(int((1-burnin)*num_samples))
    samples  = np.zeros(num_samples)
    # The number of samples in the burn in phase
    idx_burnin = int(burnin * num_samples)

    # Set the current state to the initial state
    curr_state = initial_state
    curr_likeli = likelihood(data, curr_state, sigs, prior_guesses)

    for i in range(num_samples):
        # The proposal distribution sampling and comparison
        #   occur within the mcmc_updater routine
        curr_state, curr_likeli = mcmc_updater(
            curr_state=curr_state,
            curr_like=curr_likeli,
            likelihood_function_=likelihood,
            proposal_distr=proposal_distribution,
            data = data, 
            sigs = sigs, 
            prior_guesses = prior_guesses
        )

        # Append the current state to the list of samples
        #if i >= idx_burnin:
            # Only append after the burnin to avoid including
            #   parts of the chain that are prior-dominated
            #samples[i-idx_burnin] = curr_state
            
        samples[i] = curr_state
    return samples


### Coming to main part of the program

### Setting random seed

np.random.seed(43)

pdf_name = "plots/toy_highacc.pdf"

chain_length = int(5000)
burnin = 0.1

### Setting data and parameters:


mu_prior = 500


sig_prior, sig_like = np.sqrt(100_000), np.sqrt(10_000)
sig_propose = np.sqrt(100)   #20_000, 800*800*2, 100

sigs = (sig_prior, sig_like, sig_propose)

prior_guesses = mu_prior

initial_state = 0

data = (937,1018,916,1160,1033)

acceptance = 0


start_time = time.time()

### Running the algorithm
samples = metropolis_hastings(
    numerator,
    proposed_state,
    initial_state,
    data, 
    sigs, 
    prior_guesses, 
    chain_length,
    burnin=burnin
)


#Removing prior dominated part of the chain
oldsamps = samples
samples = oldsamps[int(chain_length*burnin)+1:]

end_time = time.time()
print("Ran the metropolis-hastings algorithm successfully in {} seconds!".format(end_time - start_time))



num = len(samples)

### Saving plots to pdfs



pdf_file = PdfPages(pdf_name)


#### Adding a title page just to include guess parameters:
firstPage = plt.figure(figsize=(8,6))
firstPage.clf()
txt1 = f'Prior: Normal({prior_guesses}, std = {sigs[0]})'
txt2 = f'Likelihood: Normal(Tar, std = {sigs[1]})'
txt3 = f'Proposal Distr: Normal(Tar, std = {sigs[2]})'

txt = txt1 + "\n" + txt2 + "\n" + txt3

firstPage.text(0.5,0.5,txt, transform=firstPage.transFigure, size=20, ha="center")
pdf_file.savefig()
plt.close()


#### Plotting the distribution
custom_bins = np.arange(500, 1500, 40)

plt.figure(figsize=(8,6))
plt.hist(samples, bins = custom_bins, density = True, label = "Sample Distr")

xs  = np.linspace(500, 1500, 200)
ys = norm.pdf(xs, 1003, 44)
plt.plot(xs, ys, color = "r", label = "Expected Distr (m = 1003, std = 44.7)")
#plt.hist()
plt.xlabel(r"Tar - Parameter Value")
plt.ylabel("Normalized Density: P(Tar|DO)")
plt.title("Sample mean = {}; std = {}".format(round(samples.mean(),3), round(samples.std(),3)))
plt.legend(loc = "upper right")

pdf_file.savefig()

#plt.show()
plt.close()


#Variation of Tar
plt.figure(figsize=(8,6))
plt.plot(range(1,chain_length+1), oldsamps, label = "Simulated values")
plt.ylim([0,1500])

plt.axhline(1003, color = "red", linestyle = "--", label = "True value")

plt.xlabel("Iteration No.")
plt.ylabel(r"Tar - Parameter Value")
#plt.show()
plt.title(f"Acceptance = {100*acceptance/chain_length}%")
plt.legend()
pdf_file.savefig()

pdf_file.close()

#print(samples.shape())
#print(type(samples))
print("First 10 guesses: ", samples[:10])

print("Mean of the sample: ",np.mean(samples))

print("Std of the sample: ", np.std(samples))
print("Acceptance = ", acceptance/chain_length*100, "%")
