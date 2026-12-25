import torch
import torch.nn as nn
from torch.nn import functional as F
import pickle
import json
import gc
import ctypes

# These constants are the hyperparameters
# The batch size is how many independent sequences will we process in parallel
BATCH_SIZE = 64
# The maximum context length for predictions
BLOCK_SIZE = 512
# Maximum iterations of training
MAX_ITERS = 2000
# Beginning model's amount of iterations
BEGIN_INTERATIONS = 0
# Every 100 iterations of training, print loss and save stage
EVAL_INTERVAL = 100
# The rate of learning
LEARNING_RATE = 3e-4
# I test this on my personal laptop which does not have a gpu so the cpu will be used
DEVICE = 'cpu'
EVAL_ITERS = 200
# The dimension of embedding
N_EMBD = 384
# The number of self-attention heads
N_HEAD = 6
# The number of block layers
N_LAYER = 6

# The size of self-attention heads
HEAD_SIZE = N_EMBD // N_HEAD

# file that records testing
testing_file = open('testing.txt', 'w')


def print_and_write_to_file(string_input):
    """ print and write to testing file """

    print(string_input)
    testing_file.write(f'{string_input}\n')


def filter(string):
    """ filter: take a string as input, output that same string
    but without any characters that aren't in the vocabuary"""

    output = ""
    string_index = 0
    while string_index < len(string):
        # if character not part of vocabuary, skip it
        if string[string_index] in chars:
            output += string[string_index]
        string_index += 1
    # only 1 question mark at end
    while output[-1] == '?':
        output = output[:-1]
    return output


def encode(string):
    """ encoder: take a string, output a list of integer tokens """

    tokens = []

    string_index = 0
    while string_index < len(string):
        tokens.append(vocab_to_int[string[string_index]])
        string_index += 1

    return tokens


def decode(tokens):
    """ decoder: take a encoded list of integers representing tokens output the decoded string """

    decoded = ''.join([int_to_vocab[token] for token in tokens])
    return decoded


# process the raw json data and convert it to usable text
def raw_to_processed(raw_data):
    output_data = []
    # Loop over data and write to input file
    data_looper = 0
    # only half the length since it will be using two items at a time
    while data_looper < int(len(raw_data)/2):
        # Get the question, every even number are the strings
        question = raw_data[data_looper*2]
        # Loop over the answers, every odd number are the lists
        for answer in raw_data[data_looper*2+1]:
            # Print question then answer
            output_data.append(encode(f'question: "{question.lower()}"\nanswer: "{answer.lower()}"'))
        data_looper += 1
    return output_data


# Open and read the raw training and testing data from the JSON files
raw_training_data = json.load(open('questions.json', 'r'))
raw_testing_data = json.load(open('testing.json', 'r'))

# within all the data, each known letter, number, and special character, as a token
chars = ''
for data in raw_training_data:
    if type(data) == list:
        chars += ''.join(data)
    else:
        chars += data
for data in raw_testing_data:
    if type(data) == list:
        chars += ''.join(data)
    else:
        chars += data
chars += ''.join('\n\'')
# remove duplicate characters and converts the string into a sorted list
chars = sorted(list(set(chars)))

# size of vocabuary
vocab_size = len(chars)
# create encoding mapping from characters to integers
# and decoding mapping from integers to characters
vocab_to_int = {}
int_to_vocab = {}
for i, ch in enumerate(chars):
    vocab_to_int[ch] = i
    int_to_vocab[i] = ch

# Open the files containing output of using preprocessor
train_data = raw_to_processed(raw_training_data)
validation_data = raw_to_processed(raw_testing_data)


class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self):
        """  """

        super().__init__()
        self.q = nn.Linear(N_EMBD, HEAD_SIZE, bias=False)
        self.k = nn.Linear(N_EMBD, HEAD_SIZE, bias=False)
        self.v = nn.Linear(N_EMBD, HEAD_SIZE, bias=False)
        self.tril = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))

    def forward(self, head_input):
        """  """

        # get query key and value
        query = self.q(head_input) # (<= BLOCK_SIZE, N_EMBD)
        key = self.k(head_input) # (<= BLOCK_SIZE, N_EMBD)
        value = self.v(head_input) # (<= BLOCK_SIZE, N_EMBD)
        # compute attention scores ("affinities")
        weight = query @ key.transpose(-2, -1) * HEAD_SIZE**-0.5  # (<= BLOCK_SIZE, N_EMBD) @ (N_EMBD, <= BLOCK_SIZE) -> (<= BLOCK_SIZE, <= BLOCK_SIZE)
        weight = weight.masked_fill(
            self.tril[:len(weight), :len(weight)] == 0,
            float('-inf')
        )  # (<= BLOCK_SIZE, <= BLOCK_SIZE)
        weight = F.softmax(weight, dim=-1)  # (<= BLOCK_SIZE, <= BLOCK_SIZE)
        # perform the weighted aggregation of the values
        return weight @ value  # (<= BLOCK_SIZE, <= BLOCK_SIZE) @ (<= BLOCK_SIZE, N_EMBD) -> (<= BLOCK_SIZE, N_EMBD)

    def forward_generate_front(
        self,
        inital_head_input,
        added_head_input=None,
        prev_query=None,
        prev_key=None,
        prev_value=None
    ):
        """  """

        # no query key value caching
        if added_head_input is None:
            head_input = inital_head_input
            # get query key and value
            query = self.q(head_input) # (<= BLOCK_SIZE, N_EMBD)
            key = self.k(head_input) # (<= BLOCK_SIZE, N_EMBD)
            value = self.v(head_input) # (<= BLOCK_SIZE, N_EMBD)
        # doesn't use but stores for later query key value caching
        elif prev_query.shape[0] == 0:
            head_input = torch.concat((
                inital_head_input,
                added_head_input
            ))  # (<= BLOCK_SIZE, N_EMBD)
            # get query key and value
            query = self.q(head_input) # (<= BLOCK_SIZE, N_EMBD)
            key = self.k(head_input) # (<= BLOCK_SIZE, N_EMBD)
            value = self.v(head_input) # (<= BLOCK_SIZE, N_EMBD)
        # query key value caching
        else:
            query = torch.empty((len(inital_head_input) + len(added_head_input), HEAD_SIZE))  # (<= BLOCK_SIZE, HEAD_SIZE)
            key = torch.empty((len(inital_head_input) + len(added_head_input), HEAD_SIZE))  # (<= BLOCK_SIZE, HEAD_SIZE)
            value = torch.empty((len(inital_head_input) + len(added_head_input), HEAD_SIZE))  # (<= BLOCK_SIZE, HEAD_SIZE)
            for x in range(prev_query.shape[0]):
                query[x] = prev_query[x]
                key[x] = prev_key[x]
                value[x] = prev_value[x]
            # get added query key and value
            added_query = self.q(added_head_input) # (1, N_EMBD)
            added_key = self.k(added_head_input) # (1, N_EMBD)
            added_value = self.v(added_head_input) # (1, N_EMBD)
            query[-1] = added_query[0]
            key[-1] = added_key[0]
            value[-1] = added_value[0]
        # compute attention scores ("affinities")
        weight = query @ key.transpose(-2, -1) * HEAD_SIZE**-0.5  # (<= BLOCK_SIZE, HEAD_SIZE) @ (HEAD_SIZE, <= BLOCK_SIZE) -> (<= BLOCK_SIZE, <= BLOCK_SIZE)
        weight = weight.masked_fill(
            self.tril[:len(weight), :len(weight)] == 0,
            float('-inf')
        )  # (<= BLOCK_SIZE, <= BLOCK_SIZE)
        weight = F.softmax(weight, dim=-1)  # (<= BLOCK_SIZE, <= BLOCK_SIZE)
        # perform the weighted aggregation of the values
        if added_head_input is None:
            return weight @ value  # (<= BLOCK_SIZE, <= BLOCK_SIZE) @ (<= BLOCK_SIZE, HEAD_SIZE) -> (<= BLOCK_SIZE, HEAD_SIZE)
        else:
            forward = weight @ value  # (<= BLOCK_SIZE, <= BLOCK_SIZE) @ (<= BLOCK_SIZE, HEAD_SIZE) -> (<= BLOCK_SIZE, HEAD_SIZE)
            return forward, query, key, value

    def forward_generate(self, head_input):
        """  """

        # get query key and value
        query = self.q(head_input) # (<= BLOCK_SIZE, N_EMBD)
        key = self.k(head_input) # (<= BLOCK_SIZE, N_EMBD)
        value = self.v(head_input) # (<= BLOCK_SIZE, N_EMBD)
        # compute attention scores ("affinities")
        weight = query @ key.transpose(-2, -1) * HEAD_SIZE**-0.5  # (<= BLOCK_SIZE, HEAD_SIZE) @ (HEAD_SIZE, <= BLOCK_SIZE) -> (<= BLOCK_SIZE, <= BLOCK_SIZE)
        weight = weight.masked_fill(
            self.tril[:len(weight), :len(weight)] == 0,
            float('-inf')
        )  # (<= BLOCK_SIZE, <= BLOCK_SIZE)
        weight = F.softmax(weight, dim=-1)  # (<= BLOCK_SIZE, <= BLOCK_SIZE)
        # perform the weighted aggregation of the values
        return weight @ value  # (<= BLOCK_SIZE, <= BLOCK_SIZE) @ (<= BLOCK_SIZE, HEAD_SIZE) -> (<= BLOCK_SIZE, HEAD_SIZE)

    def forward_generate_end(self, head_input, key, value):
        """  """

        # get query from q layer
        query = self.q(head_input) # query is (HEAD_SIZE)
        # compute attention scores ("affinities")
        weight = (query @ key.transpose(-2, -1)) * HEAD_SIZE**-0.5  # (HEAD_SIZE) @ (HEAD_SIZE, <= BLOCK_SIZE) -> (<= BLOCK_SIZE)
        weight = weight.masked_fill(
            self.tril[-1, :len(weight)] == 0,
            float('-inf')
        )  # (<= BLOCK_SIZE)
        weight = F.softmax(weight, dim=-1)  # (<= BLOCK_SIZE)
        # perform the weighted aggregation of the values
        return weight @ value  # (<= BLOCK_SIZE) @ (<= BLOCK_SIZE, value) -> (HEAD_SIZE)


class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self):
        """  """

        super().__init__()
        self.heads = nn.ModuleList([Head() for _ in range(N_HEAD)])
        self.project = nn.Linear(N_EMBD, N_EMBD)
        self.LayerNormal = nn.LayerNorm(N_EMBD)

    def forward(self, logits):
        """  """

        output = self.LayerNormal(logits) # (<= BLOCK_SIZE, N_EMBD)
        output = torch.cat([self.heads[h](output) for h in range(N_HEAD)], dim=-1) # (<= BLOCK_SIZE, N_EMBD)
        output = self.project(output) # (<= BLOCK_SIZE, N_EMBD)
        return output

    def forward_generate_front(
        self,
        logits,
        added_logits=None,
        prev_queries=None,
        prev_keys=None,
        prev_values=None
    ):
        """  """

        if added_logits is None:
            # no query key value caching
            output = self.LayerNormal(logits) # (<= BLOCK_SIZE, N_EMBD)
            output = torch.cat([self.heads[h].forward_generate_front(output) for h in range(N_HEAD)], dim=-1) # (<= BLOCK_SIZE, N_EMBD)
            output = self.project(output) # (<= BLOCK_SIZE, N_EMBD)
            return output
        else:
            # query key value caching
            inital_output = self.LayerNormal(logits) # (<= BLOCK_SIZE, N_EMBD)
            added_output = self.LayerNormal(added_logits) # (<= BLOCK_SIZE, N_EMBD)
            output_list = []
            next_queries_list = []
            next_keys_list = []
            next_values_list = []
            for h in range(N_HEAD):
                output, query, key, value = self.heads[h].forward_generate_front(
                    inital_output,
                    added_output,
                    prev_queries[h],
                    prev_keys[h],
                    prev_values[h]
                )  # (<= BLOCK_SIZE, N_EMBD), (<= BLOCK_SIZE, HEAD_SIZE), (<= BLOCK_SIZE, HEAD_SIZE), (<= BLOCK_SIZE, HEAD_SIZE)
                output_list.append(output)
                next_queries_list.append(query)
                next_keys_list.append(key)
                next_values_list.append(value)
            output = torch.cat(output_list, dim=-1) # (<= BLOCK_SIZE, N_EMBD)
            next_queries = torch.stack(next_queries_list, dim=0) # (N_HEAD, <= BLOCK_SIZE, HEAD_SIZE)
            next_keys = torch.stack(next_keys_list, dim=0) # (N_HEAD, <= BLOCK_SIZE, HEAD_SIZE)
            next_values = torch.stack(next_values_list, dim=0) # (N_HEAD, <= BLOCK_SIZE, HEAD_SIZE)
            output = self.project(output) # (<= BLOCK_SIZE, N_EMBD)
            return output, next_queries, next_keys, next_values

    def forward_generate(self, logits):
        """  """

        output = self.LayerNormal(logits) # (<= BLOCK_SIZE, N_EMBD)
        output = torch.cat([self.heads[h].forward_generate(output) for h in range(N_HEAD)], dim=-1) # (<= BLOCK_SIZE, N_EMBD)
        output = self.project(output) # (<= BLOCK_SIZE, N_EMBD)
        return output

    def forward_generate_end(self, logits):
        """  """

        output = self.LayerNormal(logits) # (<= BLOCK_SIZE, N_EMBD)
        kv = []
        for h in range(N_HEAD):
            # get key and value
            kv.append((self.heads[h].k(output), self.heads[h].v(output))) # both are (<= BLOCK_SIZE, N_EMBD)
        output = torch.cat([self.heads[h].forward_generate_end(output[-1, :], kv[h][0], kv[h][1]) for h in range(N_HEAD)], dim=-1) # (N_EMBD)
        output = self.project(output) # (N_EMBD)
        return output


class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self):
        """  """

        super().__init__()
        self.SelfAttention = MultiHeadAttention()
        self.FeedFoward = nn.Sequential(
            nn.LayerNorm(N_EMBD),
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.ReLU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
        )

    def forward(self, logits):
        """  """

        # apply multihead attention
        logits = logits + self.SelfAttention(logits)  # (<= BLOCK_SIZE, N_EMBD)
        # apply feed forward
        logits = logits + self.FeedFoward(logits)  # (<= BLOCK_SIZE, N_EMBD)
        return logits

    def forward_generate_front(
        self,
        logits,
        added_logits=None,
        prev_queries=None,
        prev_keys=None,
        prev_values=None
    ):
        """  """

        # apply multihead attention
        if prev_queries is None:
            # no query key value caching
            logits = logits + self.SelfAttention.forward_generate_front(logits)  # (<= BLOCK_SIZE, N_EMBD)
        else:
            # query key value caching
            forward_logits, next_queries, next_keys, next_values = self.SelfAttention.forward_generate_front(
                logits,
                added_logits,
                prev_queries,
                prev_keys,
                prev_values
            )  # (<= BLOCK_SIZE, N_EMBD), 3 * (N_HEAD, <= BLOCK_SIZE, HEAD_SIZE)
            inital_logits = torch.concat((
                logits,
                added_logits
            ))  # (<= BLOCK_SIZE, N_EMBD)
            logits = inital_logits + forward_logits  # (<= BLOCK_SIZE, N_EMBD)
        # apply feed forward
        logits = logits + self.FeedFoward(logits)  # (<= BLOCK_SIZE, N_EMBD)
        if prev_queries is None:
            return logits
        else:
            return inital_logits, logits, next_queries, next_keys, next_values

    def forward_generate(self, logits):
        """  """

        # apply multihead attention
        logits = logits + self.SelfAttention.forward_generate(logits)  # (<= BLOCK_SIZE, N_EMBD)
        # apply feed forward
        logits = logits + self.FeedFoward(logits)  # (<= BLOCK_SIZE, N_EMBD)
        return logits

    def forward_generate_end(self, logits):
        """  """

        # apply multihead attention
        logits = logits[-1, :] + self.SelfAttention.forward_generate_end(logits)  # (N_EMBD)
        # apply feed forward
        logits = logits + self.FeedFoward(logits)  # (N_EMBD)
        return logits


class GPTLanguageModel(nn.Module):

    def __init__(self):
        """  """

        super().__init__()
        # each token directly reads off the logits
        #  for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.FinalLayerNormal = nn.LayerNorm(N_EMBD)  # final layer norm
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

        # better init, not covered in the original GPT video
        #  note watch newer video that explains to make a better comment
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """  """

        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, context):
        """  """

        # context and targets are both (<= BLOCK_SIZE) tensor of integers
        token_embed = self.token_embedding_table(context)  # (<= BLOCK_SIZE, N_EMBD)
        logits = self.blocks(token_embed)  # (<= BLOCK_SIZE, N_EMBD)
        logits = self.FinalLayerNormal(logits)  # (<= BLOCK_SIZE, N_EMBD)
        logits = self.lm_head(logits)  # (<= BLOCK_SIZE, vocab_size)

        return logits

    def generate(self, context):
        """ generate tokens after  """

        # at max only get the last BLOCK_SIZE elements of context for list of embedded tokens
        token_embed = self.token_embedding_table(context[-BLOCK_SIZE:])  # (<= BLOCK_SIZE, N_EMBD)
        # when using tokens embedding to get initial logits, store here
        inital_logits = None
        # when using forward_generate_front to get next logits and hasn't reached max context length of BLOCK_SIZE, store here
        front_queries = torch.empty((N_HEAD, 0, HEAD_SIZE))  # (N_HEAD, 0, HEAD_SIZE)
        front_keys = torch.empty((N_HEAD, 0, HEAD_SIZE))  # (N_HEAD, 0, HEAD_SIZE)
        front_values = torch.empty((N_HEAD, 0, HEAD_SIZE))  # (N_HEAD, 0, HEAD_SIZE)
        # context is initally (<= BLOCK_SIZE) array of indices in the current context
        while context.tolist()[-1] != vocab_to_int['"']:
            # use tokens embedding to get logits
            # and get the predictions focus only on the last time step
            if len(token_embed) == BLOCK_SIZE or inital_logits is None:
                # no query key value caching
                inital_logits = token_embed  # (<= BLOCK_SIZE, N_EMBD)
                logits = self.blocks[0].forward_generate_front(inital_logits)  # (<= BLOCK_SIZE, N_EMBD)
            else:
                # query key value caching
                inital_logits, logits, front_queries, front_keys, front_values = self.blocks[0].forward_generate_front(
                    inital_logits,
                    token_embed[-1].unsqueeze(0),
                    front_queries,
                    front_keys,
                    front_values
                )  # (<= BLOCK_SIZE, N_EMBD), (<= BLOCK_SIZE, N_EMBD), 3 * (N_HEAD, <= BLOCK_SIZE, HEAD_SIZE)
            for index in range(1, N_LAYER-1):
                logits = self.blocks[index].forward_generate(logits)  # (<= BLOCK_SIZE, N_EMBD)
            logits = self.blocks[N_LAYER-1].forward_generate_end(logits)  # (N_EMBD)
            logits = self.FinalLayerNormal(logits)  # (N_EMBD)
            logits = self.lm_head(logits)  # (vocab_size)

            # apply softmax to get probabilities
            probabilities = F.softmax(logits, dim=-1)  # (vocab_size)
            # sample from the distribution
            context_next_part = torch.multinomial(probabilities, num_samples=1)  # (1)
            # append sampled index to the running sequence
            context = torch.cat((context, context_next_part), dim=0)  # (current context length + 1)

            if len(token_embed) == BLOCK_SIZE:
                # shift list of embedded tokens and add the one for context_next_part
                for looper in range(1, BLOCK_SIZE):
                    token_embed[looper - 1] = token_embed[looper]
                token_embed[BLOCK_SIZE - 1] = self.token_embedding_table(context_next_part)
            else:
                # add next token to the token embedding
                token_embed = torch.concat((
                    token_embed,
                    self.token_embedding_table(context_next_part)[0].unsqueeze(0)
                ))

        return context


def batch(model, data):
    """ get a batch of training data """

    # loss to return
    loss = torch.tensor(0)
    batch_index = 0
    while batch_index < BATCH_SIZE:
        # load block sized chunks of a batch of the data for inputs context and targets
        data_batch = data[torch.randint(len(data), (1,))[0]]
        # Add block_size amount of newline characters
        for i in range(BLOCK_SIZE):
            data_batch = encode('\n') + data_batch
        # index of data batch
        data_batch_index = torch.randint(len(data_batch) - BLOCK_SIZE, (1,))[0]

        # restart loop iteration if learning tokens of questions instead of answers
        if '?"\nanswer: "i don\'t know' in decode(data_batch[data_batch_index:data_batch_index + BLOCK_SIZE]):
            # remove loss calculation involving newline characters at the front
            crop_front = 0
            for block_index in range(BLOCK_SIZE):
                if data_batch[data_batch_index + block_index + 1] == vocab_to_int['\n']:
                    crop_front += 1
                else:
                    break

            context = torch.zeros([BLOCK_SIZE - crop_front], dtype=torch.long, device=DEVICE)
            target = torch.zeros([BLOCK_SIZE - crop_front], dtype=torch.long, device=DEVICE)

            for block_index in range(BLOCK_SIZE - crop_front):
                context[block_index] = data_batch[data_batch_index + block_index + crop_front]
                target[block_index] = data_batch[data_batch_index + block_index + crop_front + 1]

            # calculate loss and add to total
            logit = model.forward(context)
            loss = loss + F.cross_entropy(logit, target)

            # increase index
            batch_index += 1

    loss = loss / BATCH_SIZE

    return loss


# this property improves performance for this function
@torch.no_grad()
def estimate_loss(model, step, model_index):
    """ estimate the model's loss """

    model.eval()
    losses = torch.zeros(EVAL_ITERS)
    for looper in range(EVAL_ITERS):
        losses[looper] = batch(model, train_data).item()
    out_train = losses.mean()
    losses = torch.zeros(EVAL_ITERS)
    for looper in range(EVAL_ITERS):
        losses[looper] = batch(model, validation_data).item()
    out_validate = losses.mean()
    model.train()

    # print the step and losses
    print_and_write_to_file(f'step {step}: train loss {out_train:.4f}')
    # this is to align it with train loss during printing
    aligment_spacing = ' ' * len(str(step))
    print_and_write_to_file(f'  {aligment_spacing}  validate loss {out_validate:.4f}')

    # save model
    with open(f'model{model_index}.pkl', 'wb') as f:
        pickle.dump(model, f)


def model_information_printer(parameters, mode_index=None):
    """ print the model's parameters and index if in testing mode """

    # get number of parameters
    parameter_count = 0
    for parameter in parameters:
        parameter_count += parameter.numel()

    # print the number of parameters measured in millions in the model
    # and it's index
    print_and_write_to_file('')
    if mode_index is None:
        print_and_write_to_file(f'model has {parameter_count/1e6} million parameters')
    else:
        print_and_write_to_file(f'model {mode_index} has {parameter_count/1e6} million parameters')
    print_and_write_to_file('')


def question_answerer(model, question_string):
    """ input question and generate answer """

    # encode question
    question = encode(f'question: "{filter(question_string)}?"\nanswer: "i don\'t know')

    # generate from the model
    context = torch.zeros(
        len(question),
        dtype=torch.long,
        device=DEVICE
    )
    for looper in range(len(question)):
        context[looper] = question[looper]
    generated = model.generate(context)

    # blank line between separate sets of questions and answers
    print_and_write_to_file('')

    # generated only has 1 element, this is the string with the question and answer
    output_as_string = decode(generated.tolist())

    # make sure there are not multiple newlines between separate sets of questions and answers
    while output_as_string[0] == '\n':
        output_as_string = output_as_string[1:]
    while '\n\n' in output_as_string:
        output_as_string = output_as_string.replace('\n\n', '')

    # print question and answer
    print_and_write_to_file(output_as_string)


# free torch memory usage on cpu mode after training done
def trim_memory():
  libc = ctypes.CDLL("libc.so.6")
  return libc.malloc_trim(0)


# Manually set seed for ai for consistent results during testing and such
torch.manual_seed(1337)

# Ask user if they want to retrain the models
mode = input('retrain the models (y/n): ').lower()
testing_file.write(f'retrain the models (y/n): {mode}\n')

# train the model
if mode == 'y':
    # index for stages
    model_index = int(BEGIN_INTERATIONS/EVAL_INTERVAL)

    # create the 0th model if doesn't exist
    if BEGIN_INTERATIONS == 0:
        model = GPTLanguageModel()
        model.to(DEVICE)
        with open(f'model0.pkl', 'wb') as f:
            pickle.dump(model, f)
    # load model
    else:
        with open(f'model{int(BEGIN_INTERATIONS/EVAL_INTERVAL)}.pkl', 'rb') as f:
            model = pickle.load(f)

    # print the number of parameters in the model
    model_information_printer(model.parameters())

    # create a PyTorch optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for iteration in range(BEGIN_INTERATIONS, MAX_ITERS):

        # every EVAL_INTERVAL evaluate the loss on train and val sets
        if iteration % EVAL_INTERVAL == 0:
            estimate_loss(model, iteration, model_index)
            model_index += 1

        # evaluate the loss
        model_loss = batch(model, train_data)
        if model_loss.tolist() != 0: # don't evaluate if the loss is zero
            optimizer.zero_grad(set_to_none=True)
            model_loss.backward()
            optimizer.step()

    # estimate the loss of the final model
    estimate_loss(model, MAX_ITERS, int(MAX_ITERS/EVAL_INTERVAL))

    del model_loss
    del model
    del optimizer
    gc.collect()

    trim_memory()

# ask user if they want to test the models
mode = input('test the models (y/n): ').lower()
testing_file.write(f'test the models (y/n): {mode}\n')

# input question from user for only last model
if mode != 'y':
    # load model
    with open(f'model{int(MAX_ITERS/EVAL_INTERVAL)}.pkl', 'rb') as f:
        model = pickle.load(f)
    model.to(DEVICE)

    # print the number of parameters in the model
    model_information_printer(model.parameters())

    # input question from user and get answer from model
    user_question = input('question: ').lower()
    testing_file.write(f'question: {user_question}\n')
    question_answerer(model, user_question)

# test questions from file for the saved model stages
else:
    # load testing questions from file
    questions = json.load(open('testing.json', 'r'))

    # loop over each model file
    for model_index in range(int(BEGIN_INTERATIONS/EVAL_INTERVAL), int(MAX_ITERS/EVAL_INTERVAL)+1):
        # load model file
        with open(f'model{model_index}.pkl', 'rb') as f:
            model = pickle.load(f)
        model.to(DEVICE)

        # print the number of parameters in the model and it's index
        model_information_printer(model.parameters(), model_index)

        # test model with each question
        looper = 0
        while looper < int(len(questions)/2):
            question_answerer(model, questions[looper*2])
            looper += 1

        print_and_write_to_file('')
