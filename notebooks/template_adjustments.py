#!/usr/bin/env python
# coding: utf-8

# # Template adjustments

# In[ ]:


from classgraphic.essential import *

# In[ ]:


df = px.data.iris()

describe(df, transpose=True).show()


# The defaults are sane, but everybody has different requirements.
#
# ## Layout dimensions
#
# Maybe the default height is too much or too little, same for width. You can either use your own template add it to `pio` (plotly io), and use `set_default_template("template_name")`, where template_name is the string that identifies your template.
#
# Or, if you did a `*` import from `essential`, you can simply modify the active template ("dion") this way:

# In[ ]:


from classgraphic.template import pio

pio.templates["dion"].layout.width = 1000
pio.templates["dion"].layout.height = 600
pio.templates["dion"].layout.autosize = False


# In[ ]:


describe(df, transpose=True).show()


# ## Font properties
#
# Customizing the title default font family, color and size:

# In[ ]:


pio.templates["dion"].layout.title.font.family = "Courier New"
pio.templates["dion"].layout.title.font.color = "red"
pio.templates["dion"].layout.title.font.size = 16


# In[ ]:


describe(df, transpose=True).show()


# # Adjusting Margins

# In[ ]:


pio.templates["dion"].layout.margin.l = 0


# In[ ]:


describe(df, transpose=True).show()


# ## Using a different template

# In[ ]:


pio.templates


# In[ ]:


set_default_template("seaborn")


# In[ ]:


describe(df, transpose=True).show()
